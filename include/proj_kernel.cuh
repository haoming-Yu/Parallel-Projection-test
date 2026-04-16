#ifndef __PROJ_KERNEL_H__
#define __PROJ_KERNEL_H__ 

#include <cstdint>

struct Point3D {
    float x, y, z;
    uint8_t r, g, b;
};

void computeCameraSpace(const uint16_t* h_depth, const uint8_t* h_rgb,
    int width, int height, 
    const float fx, const float fy, const float cx, const float cy
);

void transformAndCompute(const uint16_t* h_depth, const uint8_t* h_rgb, 
    int width, int height, 
    const float fx, const float fy, const float cx, const float cy, 
    float extrinsic[4][4]
); 

void alignDepthToEvent(
    const uint16_t* h_depth,
    const uint8_t* h_rgb,
    int src_w, int src_h,
    const float src_fx, const float src_fy, const float src_cx, const float src_cy, 
    float extrinsic[4][4],
    int dst_w, int dst_h,
    const float dst_fx, const float dst_fy, const float dst_cx, const float dst_cy,
    uint8_t* h_out_pixels // output pixels, a CPU memory pointer, which needs to be allocated before calling this function
);

#endif