#include <iostream>
#include <string>
#include <map>
#include <vector>
#include <chrono>
#include <filesystem>
#include <opencv2/opencv.hpp>

// Include HighFive headers individually to ensure compound support is active
#include <highfive/highfive.hpp>
#include <highfive/H5File.hpp>
#include <highfive/H5DataSet.hpp>
#include <highfive/H5DataSpace.hpp>
#include <highfive/H5DataType.hpp>

#include "proj_kernel.cuh"
#include "json.hpp"
#include "calib_info.hpp"

using json = nlohmann::json;

namespace fs = std::filesystem;

// 1. Corrected struct definition (added semicolon at the end)
struct Event {
    uint16_t x;
    uint16_t y;
    int16_t p;
    int64_t t;
};

struct DataGroup {
    std::string rgb_path;
    std::string depth_path;
    std::string event_path;
};

cv::Mat getEventImage(const std::vector<Event>& events, int width, int height) {
    cv::Mat ev_img(height, width, CV_8UC3, cv::Scalar(128, 128, 128));
    for (const auto& e : events) {
        if (e.p > 0) {
            ev_img.at<cv::Vec3b>(e.y, e.x) = cv::Vec3b(0, 0, 255); // Red for positive polarity
        } else {
            ev_img.at<cv::Vec3b>(e.y, e.x) = cv::Vec3b(255, 0, 0); // Blue for negative polarity
        }
    }

    return ev_img;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <root_folder_path>" << " <stereo_config_json_file>" << std::endl;
        return -1;
    }

    // for debugging
    fs::path output_dir = "test_output";
    if (!fs::exists(output_dir)) {
        fs::create_directories(output_dir);
    }

    fs::path root_path = argv[1];
    fs::path frame_dir = root_path / "frame";
    fs::path event_dir = root_path / "event";

    if (!fs::exists(frame_dir) || !fs::exists(event_dir)) {
        std::cerr << "Error: 'frame' or 'event' subdirectory missing!" << std::endl;
        return -1;
    }

    fs::path config_path = argv[2];
    if (!fs::exists(config_path)) {
        std::cerr << "Error: config file missing!" << std::endl;
        return -1;
    }

    std::ifstream config_file(config_path);
    json config;
    try {
        config_file >> config;
    } catch (json::exception& e) {
        std::cerr << "Error: config file is not valid JSON!" << std::endl;
        return -1;
    }

    calib_info calib_info(config);

    std::map<std::string, DataGroup> multi_modal_data;

    // Scan for RGB and Depth
    for (const auto& entry : fs::directory_iterator(frame_dir)) {
        std::string stem = entry.path().stem().string();
        if (stem.find("_rgb") != std::string::npos) {
            std::string prefix = stem.substr(0, stem.find("_rgb"));
            multi_modal_data[prefix].rgb_path = entry.path().string();
        } else if (stem.find("_depth") != std::string::npos) {
            std::string prefix = stem.substr(0, stem.find("_depth"));
            multi_modal_data[prefix].depth_path = entry.path().string();
        }
    }

    // Scan for Event H5
    for (const auto& entry : fs::directory_iterator(event_dir)) {
        if (entry.path().extension() == ".h5") {
            std::string stem = entry.path().stem().string();
            std::string prefix = stem.substr(0, stem.find("_")); 
            multi_modal_data[prefix].event_path = entry.path().string();
        }
    }

    std::cout << "Found " << multi_modal_data.size() << " sequences." << std::endl;
    double total_duration_ms = 0.0;
    int frame_count = 0;

    for (auto const& [prefix, data] : multi_modal_data) {
        if (data.rgb_path.empty() || data.depth_path.empty() || data.event_path.empty()) {
            continue;
        }

        try {
            HighFive::File file(data.event_path, HighFive::File::ReadOnly);

            HighFive::CompoundType event_type({
                {"x", HighFive::AtomicType<uint16_t>{}},
                {"y", HighFive::AtomicType<uint16_t>{}},
                {"p", HighFive::AtomicType<int16_t>{}},
                {"t", HighFive::AtomicType<int64_t>{}}
            });

            // 3. Use getAttribute instead of getDataSet for metadata
            int64_t start_ts = 0, end_ts = 0;
            if(file.hasAttribute("start_ts")) file.getAttribute("start_ts").read(start_ts);
            if(file.hasAttribute("end_ts")) file.getAttribute("end_ts").read(end_ts);

            // Load the "events" compound dataset
            HighFive::DataSet dataset = file.getDataSet("events");
            size_t num_events = dataset.getSpace().getDimensions()[0];
            std::vector<Event> events_buf(num_events);
            dataset.read(events_buf.data(), event_type);

            std::cout << "Prefix: " << prefix 
                      << " | Events: " << events_buf.size() 
                      << " | Duration: " << (end_ts - start_ts) << " us" << std::endl;

            // Load Images
            cv::Mat rgb = cv::imread(data.rgb_path, cv::IMREAD_COLOR);
            cv::Mat depth = cv::imread(data.depth_path, cv::IMREAD_UNCHANGED);
            
            // only backproject to depth camera's coordinate space
            // computeCameraSpace(
            //     depth.ptr<uint16_t>(),
            //     rgb.ptr<uint8_t>(), 
            //     depth.cols, depth.rows, 
            //     calib_info.rgb.fx, calib_info.rgb.fy, calib_info.rgb.cx, calib_info.rgb.cy
            // );

            // transformAndCompute(
            //     depth.ptr<uint16_t>(),
            //     rgb.ptr<uint8_t>(), 
            //     depth.cols, depth.rows, 
            //     calib_info.rgb.fx, calib_info.rgb.fy, calib_info.rgb.cx, calib_info.rgb.cy,
            //     calib_info.extrinsic_e2r
            // );

            int dst_w = calib_info.event.width;
            int dst_h = calib_info.event.height;

            float ext_r2e[4][4];
            cv::Mat T_in(4, 4, CV_32F, calib_info.extrinsic_e2r);
            cv::Mat T_out = T_in.inv();
            memcpy(ext_r2e, T_out.data, sizeof(float) * 16);

            auto start = std::chrono::high_resolution_clock::now();
            std::vector<uint8_t> out_buffer(dst_w * dst_h * 3);
            alignDepthToEvent(
                depth.ptr<uint16_t>(),
                rgb.ptr<uint8_t>(),
                depth.cols, depth.rows,
                calib_info.rgb.fx, calib_info.rgb.fy, calib_info.rgb.cx, calib_info.rgb.cy,
                ext_r2e,
                dst_w, dst_h,
                calib_info.event.fx, calib_info.event.fy, calib_info.event.cx, calib_info.event.cy,
                out_buffer.data()
            );
            auto end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double, std::milli> elapsed = end - start;
            total_duration_ms += elapsed.count();
            frame_count++;
            cv::Mat event_aligned_view(dst_h, dst_w, CV_8UC3, out_buffer.data());
            cv::Mat raw_event_view = getEventImage(events_buf, dst_w, dst_h);

            // for debug
            cv::Mat overlay;
            cv::addWeighted(event_aligned_view, 0.6, raw_event_view, 0.4, 0, overlay);
            // cv::imwrite((output_dir / ("warped_" + prefix + ".png")).string(), event_aligned_view);
            cv::imwrite((output_dir / ("event_raw_" + prefix + ".png")).string(), raw_event_view);
            cv::imwrite((output_dir / ("overlay_" + prefix + ".png")).string(), overlay);

            std::cout << "Processed " << prefix << " -> Saved to " << output_dir << std::endl;
        } catch (const HighFive::Exception& err) {
            std::cerr << "HighFive Error in " << prefix << ": " << err.what() << std::endl;
            continue;
        }
    }

    if (frame_count > 0) {
        double avg_time = total_duration_ms / frame_count;
        std::cout << "\n" << std::string(30, '=') << "\n";
        std::cout << "Final Stats:\n";
        std::cout << "Avg Latency : " << avg_time << " ms\n";
        std::cout << "Avg throughput: " << 1000.0 / avg_time << " FPS\n";
        std::cout << std::string(30, '=') << std::endl;
    }

    std::cout << "Processing completed." << std::endl;
    return 0;
}