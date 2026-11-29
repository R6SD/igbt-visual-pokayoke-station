#include "http_internal.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace igbt {

void StationHttpServer::register_mjpeg_routes() {
    auto make_mjpeg_handler = [this](bool is_crop) -> httplib::Server::Handler {
        return [this, is_crop](const httplib::Request&, httplib::Response& res) {
            int cur = active_mjpeg_streams_.load();
            while (true) {
                if (cur >= kMaxConcurrentMjpegStreams) {
                    res.status = 503;
                    res.set_header("Retry-After", "2");
                    res.set_content(R"({"detail":"MJPEG_STREAM_LIMIT_REACHED"})", "application/json");
                    return;
                }
                if (active_mjpeg_streams_.compare_exchange_weak(cur, cur + 1)) {
                    break;
                }
            }

            struct StreamSlotGuard {
                std::atomic<int>& counter;
                std::atomic<bool> released{false};
                explicit StreamSlotGuard(std::atomic<int>& c) : counter(c) {}
                void release() noexcept {
                    if (!released.exchange(true)) {
                        counter.fetch_sub(1);
                    }
                }
                ~StreamSlotGuard() { release(); }
                StreamSlotGuard(const StreamSlotGuard&) = delete;
                StreamSlotGuard& operator=(const StreamSlotGuard&) = delete;
            };
            auto slot_guard = std::make_shared<StreamSlotGuard>(active_mjpeg_streams_);

            res.status = 200;
            res.set_header("Cache-Control", "no-store");

            struct StreamState {
                std::shared_ptr<StreamSlotGuard> slot_guard;
                uint64_t last_seq{0};
                double no_frame_since{-1.0};
                double last_new_frame_at{-1.0};
            };
            auto st = std::make_shared<StreamState>();
            st->slot_guard = std::move(slot_guard);
            auto releaser_guard = st->slot_guard;

            res.set_chunked_content_provider(
                "multipart/x-mixed-replace; boundary=frame",
                [this, is_crop, st](std::size_t, httplib::DataSink& sink) -> bool {
                    if (stopping_.load() || !sink.is_writable()) {
                        st->slot_guard->release();
                        return false;
                    }
                    const bool engine_active = camera_.camera_online() || camera_.is_running();
                    const double timeout_s = engine_active
                                                 ? http_internal::kStreamNoFrameTimeoutS
                                                 : http_internal::kStreamOfflineTimeoutS;
                    const int slice_ms = engine_active ? 200 : 120;

                    WaitJpegResult frame = camera_.wait_for_jpeg(st->last_seq, slice_ms, is_crop);
                    if (stopping_.load() || !sink.is_writable()) {
                        st->slot_guard->release();
                        return false;
                    }

                    const double now = monotonic_seconds();
                    if (frame.has_frame() && frame.seq != st->last_seq) {
                        st->last_seq = frame.seq;
                        st->last_new_frame_at = now;
                        st->no_frame_since = -1.0;

                        std::string header =
                            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                            std::to_string(frame.jpeg.size()) + "\r\n\r\n";
                        std::string packet;
                        packet.reserve(header.size() + frame.jpeg.size() + 2);
                        packet.append(header);
                        packet.append(reinterpret_cast<const char*>(frame.jpeg.data()), frame.jpeg.size());
                        packet.append("\r\n");

                        if (!sink.write(packet.data(), packet.size())) {
                            st->slot_guard->release();
                            return false;
                        }
                        if (!engine_active) {
                            sink.done();
                            st->slot_guard->release();
                            return true;
                        }
                        return true;
                    }

                    if (!engine_active) {
                        if (st->no_frame_since < 0.0) st->no_frame_since = now;
                        if ((now - st->no_frame_since) >= timeout_s || st->last_new_frame_at >= 0.0) {
                            sink.done();
                            st->slot_guard->release();
                            return true;
                        }
                    } else if (st->last_new_frame_at >= 0.0) {
                        if ((now - st->last_new_frame_at) >= timeout_s) {
                            sink.done();
                            st->slot_guard->release();
                            return true;
                        }
                    } else {
                        if (st->no_frame_since < 0.0) st->no_frame_since = now;
                        if ((now - st->no_frame_since) >= timeout_s) {
                            sink.done();
                            st->slot_guard->release();
                            return true;
                        }
                    }
                    return true;
                },
                [releaser_guard](bool) {
                    releaser_guard->release();
                }
            );
        };
    };

    svr_.Get("/api/camera/stream", make_mjpeg_handler(false));
    svr_.Get("/api/camera/stream_crop", make_mjpeg_handler(true));
}

}  // namespace igbt
