#pragma once

#include "igbt/training_manager.hpp"

#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

namespace igbt::training_internal {

std::string trim_copy(const std::string& s);
std::string to_lower_copy(std::string s);
std::string to_upper_copy(std::string s);

int label_class_index(const std::string& label);
int coco_category_id(const std::string& label);
bool is_ungrouped_tube(const std::string& tube_id);

bool is_valid_box_coords(const Box& b);
Box normalize_crop_box(const std::optional<Box>& maybe_box);
std::string format_box_csv(const Box& b);

std::string compact_utc_timestamp(bool include_date);
bool write_json_atomic(const std::filesystem::path& p, const json& doc);
std::optional<json> read_json_file(const std::filesystem::path& p);
std::string sha256_file_hex(const std::filesystem::path& p);

double round_to(double val, int decimals);
std::string sanitize_identifier(const std::string& raw, std::size_t max_len = 64);
std::vector<std::string> extract_json_str_set(
    const json& obj,
    std::initializer_list<const char*> keys,
    bool exclude_ungrouped = false,
    bool lowercase = false
);

}  // namespace igbt::training_internal
