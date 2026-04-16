#ifndef __CALIB_INFO_HPP__
#define __CALIB_INFO_HPP__ 

#include "json.hpp"

struct pinhole_cam
{
    float fx, fy, cx, cy;
    int width, height;
    float distort_k[2];
    float distort_p[2];

    // constructor
    pinhole_cam(nlohmann::json &json) : fx(json["fx"]), fy(json["fy"]), cx(json["cx"]), cy(json["cy"]), width(json["width"]), height(json["height"]) {
        for (int i = 0; i < 2; i++) {
            distort_k[i] = json["k"][i];
            distort_p[i] = json["p"][i];
        }
    }
};

struct calib_info
{
    pinhole_cam rgb;
    pinhole_cam event;
    float extrinsic_e2r[4][4]; // sorted by first row next column

    // constructor
    calib_info(nlohmann::json &json) : rgb(json["rgb"]), event(json["event"]) {
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                extrinsic_e2r[i][j] = json["extrinsic_matrix_event2rgb"][i][j];
            }
        }
    }
};

#endif