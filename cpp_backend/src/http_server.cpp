#include "igbt/http_server.hpp"
#include "http/http_internal.hpp"

#include <chrono>
#include <cstdio>
#include <utility>
#include <vector>

namespace igbt {

std::filesystem::path StationHttpServer::detect_default_package_root() {
    std::vector<std::filesystem::path> roots;
    std::error_code ec;
    roots.push_back(std::filesystem::current_path(ec));

    wchar_t exe_buf[MAX_PATH * 4]{};
    DWORD n = GetModuleFileNameW(nullptr, exe_buf, static_cast<DWORD>(std::size(exe_buf)));
    if (n > 0) {
        std::filesystem::path exe_dir = std::filesystem::path(exe_buf).parent_path();
        roots.push_back(exe_dir);
        if (exe_dir.has_parent_path()) roots.push_back(exe_dir.parent_path());
        if (exe_dir.parent_path().has_parent_path()) roots.push_back(exe_dir.parent_path().parent_path());
    }

    for (const auto& base : roots) {
        if (base.empty()) continue;
        auto pkg = base / "IGBT_PokaYoke_Development_Package";
        if (std::filesystem::is_directory(pkg, ec)) {
            return std::filesystem::weakly_canonical(pkg, ec);
        }
        if (std::filesystem::is_directory(base / "web" / "dist", ec) ||
            std::filesystem::is_directory(base / "src" / "igbt_pokayoke", ec)) {
            return std::filesystem::weakly_canonical(base, ec);
        }
    }
    return std::filesystem::current_path(ec) / "IGBT_PokaYoke_Development_Package";
}

std::filesystem::path StationHttpServer::detect_default_data_dir() {
    std::string env_dir = http_internal::read_process_env_utf8("IGBT_DATA_DIR");
    if (!env_dir.empty()) {
        std::error_code ec;
        return std::filesystem::absolute(path_from_utf8(env_dir), ec);
    }
    return detect_default_package_root() / "data";
}

std::filesystem::path StationHttpServer::detect_default_web_dist_dir() {
    std::string env_dir = http_internal::read_process_env_utf8("IGBT_WEB_DIST_DIR");
    if (!env_dir.empty()) {
        std::error_code ec;
        return std::filesystem::absolute(path_from_utf8(env_dir), ec);
    }
    return detect_default_package_root() / "web" / "dist";
}

std::filesystem::path StationHttpServer::detect_default_assets_dir() {
    return detect_default_package_root() / "assets";
}

StationHttpServer::StationHttpServer(
    StationDatabase& db,
    LiveCameraEngine& camera,
    TrainingManager& training,
    StationServerOptions options
)
    : db_(db),
      camera_(camera),
      training_(training),
      options_(std::move(options)),
      debug_bypass_red_rabbit_(options_.debug_bypass_red_rabbit),
      red_rabbit_(
          db_,
          "STATION_01",
          RedRabbitPolicy{},
          default_wall_clock_ms,
          http_internal::has_recent_crash_dump(options_.data_dir.empty() ? db_.data_root() : options_.data_dir)
      ) {
    if (options_.data_dir.empty()) {
        options_.data_dir = db_.data_root();
    }
    if (options_.web_dist_dir.empty()) {
        options_.web_dist_dir = detect_default_web_dist_dir();
    }
    if (options_.assets_dir.empty()) {
        options_.assets_dir = detect_default_assets_dir();
    }

    const AdamModbusConfig adam_cfg = http_internal::resolve_adam_config(options_, options_.data_dir, auth_);
    if (adam_cfg.enabled) {
        auto driver = std::make_unique<AdamModbusDioDriver>(
            adam_cfg,
            [this]() { return camera_.is_running(); },
            [this]() { return camera_.last_vision_tick_ms(); },
            [this](bool fault_locked, const std::string& reason) {
                try {
                    if (fault_locked && !reason.empty()) {
                        db_.rr_append_lock_audit(
                            "WATCHDOG_FAULT_LOCK",
                            "SYSTEM",
                            "SYSTEM",
                            reason,
                            "ADAM Modbus TCP 看门狗或安全输入触发硬件故障落锁",
                            std::nullopt,
                            default_wall_clock_ms()
                        );
                    }
                } catch (const std::exception& exc) {
                    std::fprintf(stderr, "[StationHttpServer] Failed to write WATCHDOG_FAULT_LOCK audit: %s\n", exc.what());
                }
            }
        );
        driver->start();
        interlock_ = std::move(driver);
    } else {
        interlock_ = std::make_unique<ShadowNoopInterlock>();
    }

    red_rabbit_.set_interlock_callback([this](InterlockSignal sig) {
        if (interlock_) interlock_->set_interlock(sig);
    });

    const MesClientConfig mes_cfg = http_internal::resolve_mes_config(options_, options_.data_dir, auth_);
    mes_worker_ = std::make_unique<MesSyncWorker>(
        db_,
        mes_cfg,
        options_.data_dir / "mes_config.json",
        mes_default_wall_clock_ms,
        [this](InterlockSignal sig) {
            if (!interlock_) return;
            const DioHealthStatus dio = interlock_->health_status();
            if (!dio.fault_locked) {
                interlock_->set_interlock(sig);
            }
        },
        [this](const std::string& lot_id, const std::string& actor_id) {
            try {
                (void)red_rabbit_.trigger_challenge("LOT_CHANGE", lot_id, actor_id);
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Failed to trigger LOT_CHANGE RedRabbit: %s\n", exc.what());
            }
        }
    );
    mes_worker_->start();

    wire_camera_callbacks();

    if (options_.initial_work_mode == "strict" || options_.initial_work_mode == "debug") {
        camera_.set_work_mode(options_.initial_work_mode);
    }

    svr_.new_task_queue = [] { return new httplib::ThreadPool(24); };
    svr_.set_payload_max_length(http_internal::kMaxOnnxUploadBytes);
    svr_.set_read_timeout(15, 0);
    svr_.set_write_timeout(15, 0);

    register_routes();
    register_static_and_spa_routes();
}

StationHttpServer::~StationHttpServer() {
    stop();
}

void StationHttpServer::register_routes() {
    svr_.set_pre_routing_handler([](const httplib::Request& req, httplib::Response& res) {
        if (req.has_header("Host") && !http_internal::is_trusted_loopback_host(req.get_header_value("Host"))) {
            http_internal::send_error(res, 400, "Invalid host header");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    register_station_routes();
    register_mjpeg_routes();
    register_model_routes();
    register_training_routes();
    register_audit_routes();
}

bool StationHttpServer::listen_blocking() {
    stopping_.store(false);
    autoload_latest_verified_model();
    if (options_.enable_live_camera) {
        camera_.start();
    }

    int port = options_.port;
    if (port <= 0) {
        port = svr_.bind_to_any_port(options_.host.c_str());
        if (port <= 0) return false;
    } else if (!svr_.bind_to_port(options_.host.c_str(), port)) {
        return false;
    }
    bound_port_.store(port);
    running_.store(true);
    start_maintenance_thread();
    const bool ok = svr_.listen_after_bind();
    running_.store(false);
    stop_maintenance_thread();
    if (options_.enable_live_camera) {
        camera_.stop();
    }
    return ok;
}

int StationHttpServer::start_background() {
    if (running_.load()) {
        return bound_port_.load();
    }
    stopping_.store(false);
    autoload_latest_verified_model();
    if (options_.enable_live_camera) {
        camera_.start();
    }

    int port = options_.port;
    if (port <= 0) {
        port = svr_.bind_to_any_port(options_.host.c_str());
        if (port <= 0) return -1;
    } else if (!svr_.bind_to_port(options_.host.c_str(), port)) {
        return -1;
    }
    bound_port_.store(port);
    running_.store(true);
    start_maintenance_thread();

    server_thread_ = std::thread([this]() {
        svr_.listen_after_bind();
        running_.store(false);
    });

    for (int i = 0; i < 50 && !svr_.is_running() && running_.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return port;
}

void StationHttpServer::start_maintenance_thread() {
    stop_maintenance_thread();
    maintenance_thread_ = std::thread([this]() {
        std::unique_lock<std::mutex> lk(maintenance_mutex_);
        while (!stopping_.load()) {
            if (maintenance_cv_.wait_for(lk, std::chrono::minutes(5), [this]() {
                    return stopping_.load();
                })) {
                break;
            }
            lk.unlock();
            try {
                (void)db_.enforce_evidence_quota();
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Maintenance enforce_evidence_quota error: %s\n", exc.what());
            }
            try {
                red_rabbit_.evaluate_periodic_triggers();
            } catch (const std::exception& exc) {
                std::fprintf(stderr, "[StationHttpServer] Maintenance RedRabbit trigger error: %s\n", exc.what());
            }
            lk.lock();
        }
    });
}

void StationHttpServer::stop_maintenance_thread() {
    maintenance_cv_.notify_all();
    if (maintenance_thread_.joinable()) {
        maintenance_thread_.join();
    }
}

void StationHttpServer::stop() {
    stopping_.store(true);
    maintenance_cv_.notify_all();
    if (mes_worker_) {
        mes_worker_->stop();
    }
    if (interlock_) {
        interlock_->stop();
    }
    if (svr_.is_running()) {
        svr_.stop();
    }
    if (server_thread_.joinable()) {
        server_thread_.join();
    }
    stop_maintenance_thread();
    running_.store(false);
    if (options_.enable_live_camera && camera_.is_running()) {
        camera_.stop();
    }
}

}  // namespace igbt
