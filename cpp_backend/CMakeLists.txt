cmake_minimum_required(VERSION 3.20)
project(igbt_pokayoke_cpp VERSION 4.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MINGW OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options(-Wall -Wextra -Wshadow -Wno-unused-parameter -Werror=return-type -O3 -Wa,-mbig-obj)
endif()

add_compile_definitions(
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    _WIN32_WINNT=0x0A00
    UNICODE
    _UNICODE
)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio dnn ml calib3d)

find_path(SQLITE3_INCLUDE_DIR sqlite3.h REQUIRED)
find_library(SQLITE3_LIBRARY NAMES sqlite3 libsqlite3 REQUIRED)

set(IGBT_CORE_SOURCES
    src/fsm.cpp
    src/vision_engine.cpp
    src/vision/vision_internal.hpp
    src/vision/view_and_contact.cpp
    src/vision/simulation_engine.cpp
    src/vision/optics_calib.cpp
    src/vision/frame_denoiser.cpp
    src/vision/camera_enumerator.cpp
    src/vision/camera_dshow.cpp
    src/vision/model_and_frame_access.cpp
    src/vision/target_tracker.cpp
    src/vision/hud_renderer.cpp
    src/vision/label_roi_and_calib.cpp
    src/vision/vision_evidence_dispatch.cpp
    src/vision/vision_pipeline.cpp
    src/vision/tube_geometry.cpp
    src/vision/hand_glove_detector.cpp
    src/vision/label_ood_classifier.cpp
    src/training_manager.cpp
    src/training/training_internal.hpp
    src/training/coco_dataset_io.cpp
    src/training/dataset_sample_store.cpp
    src/training/active_learning_inbox.cpp
    src/training/dataset_bootstrap.cpp
    src/training/training_orchestrator.cpp
    src/training/mlp_trainer.cpp
    src/training/onnx_model_registry.cpp
    src/database.cpp
    src/db/schema_migrator.cpp
    src/db/sqlite_wal_manager.cpp
    src/db/config_optics_repo.cpp
    src/db/inspection_repo.cpp
    src/db/runtime_capture_repo.cpp
    src/db/evidence_model_repo.cpp
    src/db/red_rabbit_audit_repo.cpp
    src/db/mes_outbox_repo.cpp
    src/red_rabbit.cpp
    src/hal/adam_modbus_dio.cpp
    src/mes/mes_sync_worker.cpp
    src/evidence/evidence_policy.cpp
    src/evidence/watermark_renderer.cpp
    src/evidence/ffmpeg_video_encoder.cpp
    src/http_server.cpp
    src/http/middleware.cpp
    src/http/payload_validators.cpp
    src/http/mjpeg_broadcaster.cpp
    src/http/model_lifecycle.cpp
    src/http/routes_station.cpp
    src/http/routes_models.cpp
    src/http/routes_training.cpp
    src/http/routes_audit.cpp
)

add_library(igbt_core STATIC ${IGBT_CORE_SOURCES})
target_include_directories(igbt_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${OpenCV_INCLUDE_DIRS}
    ${SQLITE3_INCLUDE_DIR}
)
target_link_libraries(igbt_core PUBLIC
    ${OpenCV_LIBS}
    ${SQLITE3_LIBRARY}
    ws2_32
    wsock32
    bcrypt
    crypt32
)
if (WIN32)
    target_link_libraries(igbt_core PUBLIC
        ole32
        oleaut32
        strmiids
        dbghelp
        iphlpapi
    )
endif()

add_executable(igbt_station_server src/main.cpp)
target_link_libraries(igbt_station_server PRIVATE igbt_core)

enable_testing()
add_executable(test_cpp_station tests/test_cpp_station.cpp)
target_link_libraries(test_cpp_station PRIVATE igbt_core)
add_test(NAME test_cpp_station COMMAND test_cpp_station)

add_executable(test_golden_replay tests/test_golden_replay.cpp)
target_link_libraries(test_golden_replay PRIVATE igbt_core)
target_compile_definitions(test_golden_replay PRIVATE
    IGBT_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/golden"
)
add_test(NAME test_golden_replay COMMAND test_golden_replay)
