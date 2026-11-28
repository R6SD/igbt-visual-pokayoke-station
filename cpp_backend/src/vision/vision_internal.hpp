#pragma once

#include <igbt/vision_engine.hpp>

#include <optional>

namespace igbt::vision_internal {

double round_to(double v, int decimals);
json box_to_json(const std::optional<Box>& b);
FSMConfig live_fsm_config(int ood_alarm_frames = 5);

void measure_workzone_exposure(
    const cv::Mat& bgr,
    double& mean_lum,
    double& over_frac,
    double& p95_lum
);

}  // namespace igbt::vision_internal
