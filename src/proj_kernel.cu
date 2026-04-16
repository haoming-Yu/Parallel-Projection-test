#include "proj_kernel.cuh"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <cfloat>

// for debug and visualization
void savePLY(const std::string& filename, const std::vector<Point3D>& points) {
    // only save points with z > 0
    std::vector<const Point3D*> valid_points;
    for (const auto& p : points) {
        if (p.z > 0) {
            valid_points.push_back(&p);
        }
    }

    std::ofstream out(filename);
    if (!out.is_open()) return;

    // write header
    out << "ply\n";
    out << "format ascii 1.0\n";
    out << "element vertex " << valid_points.size() << "\n";
    out << "property float x\n";
    out << "property float y\n";
    out << "property float z\n";
    out << "property uchar red\n";
    out << "property uchar green\n";
    out << "property uchar blue\n";
    out << "end_header\n";

    // write points
    for (const auto* p : valid_points) {
        out << p->x << " " << p->y << " " << p->z << " "
            << (int)p->r << " " << (int)p->g << " " << (int)p->b << "\n";
    }

    out.close();
    std::cout << "Successfully saved " << valid_points.size() << " points to " << filename << std::endl;
}

// to increase the performance, use CUDA constant memory to store the extrinsics
__constant__ float c_extrinsic[16];

// cuda part

// transform from depth camera's coordinate space to event camera's coordinate space
__global__ void transformPointsKernel(
    const Point3D* src_points, 
    Point3D* dst_points,
    int num_points
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        const Point3D& p_src = src_points[idx];

        if (p_src.z > 0) {
            // p_dst = M * p_src
            float x = p_src.x;
            float y = p_src.y;
            float z = p_src.z;

            dst_points[idx].x = c_extrinsic[0] * x + c_extrinsic[1] * y + c_extrinsic[2] * z + c_extrinsic[3];
            dst_points[idx].y = c_extrinsic[4] * x + c_extrinsic[5] * y + c_extrinsic[6] * z + c_extrinsic[7];
            dst_points[idx].z = c_extrinsic[8] * x + c_extrinsic[9] * y + c_extrinsic[10] * z + c_extrinsic[11];

            dst_points[idx].r = p_src.r;
            dst_points[idx].g = p_src.g;
            dst_points[idx].b = p_src.b;
        } else {
            dst_points[idx].z = 0;
        }
    }
}

// projection from depth camera to depth camera's coordinate space
__global__ void backProjectToCameraSpaceKernel(
    const uint16_t* depth_ptr, // input: depth image aligned to rgb
    const uint8_t* rgb_ptr,    // input: rgb image aligned with depth

    Point3D* points_3d,        // output: 3d point cloud of camera space

    int width, int height,
    float fx, float fy, float cx, float cy
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u < width && v < height) {
        int idx = v * width + u;
        float z = (float)depth_ptr[idx]; // mm as the unit

        if (z > 0.0f) {
            points_3d[idx].x = (u - cx) * z / fx;
            points_3d[idx].y = (v - cy) * z / fy;
            points_3d[idx].z = z;

            // BGR in OpenCV
            int rgb_idx = idx * 3;
            points_3d[idx].b = (float)rgb_ptr[rgb_idx + 0];
            points_3d[idx].g = (float)rgb_ptr[rgb_idx + 1];
            points_3d[idx].r = (float)rgb_ptr[rgb_idx + 2];
        } else {
            points_3d[idx].x = 0.0f;
            points_3d[idx].y = 0.0f;
            points_3d[idx].z = 0.0f;

            points_3d[idx].b = 0;
            points_3d[idx].g = 0;
            points_3d[idx].r = 0;
        }
    }
}

// re-project the point cloud under event camera's pixel space
// as the event camera is almost at the same place looking at the same direction, thus the reprojection will not have reprojection error for most cases.
// for now, we leave the most close thing as the depth

// cuda only support integer atomic operation, here use the bitwise sequence to simulate float atomic operation, only works for positive
__device__ static void atomicMinFloat(float* addr, float val) {
    int* addr_as_i = (int*)addr;
    int old = *addr_as_i, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) <= val) break;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
    } while (assumed != old);
}

__global__ void projectWithZBufferKernel(
    const Point3D* points_3d,
    float* depth_buffer, // has to be initialized to FLT_MAX

    uint8_t* output_image,
    int num_points, 
    int width, int height,
    float fx, float fy, float cx, float cy
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    Point3D p = points_3d[idx];
    if (p.z <= 0.0f) return;

    float x = p.x / p.z;
    float y = p.y / p.z;

    int u = __float2int_rn(fx * x + cx);
    int v = __float2int_rn(fy * y + cy);

    if (u >= 0 && u < width && v >= 0 && v < height) {
        int out_idx = v * width + u;

        atomicMinFloat(&depth_buffer[out_idx], p.z);

        __syncthreads(); // for most cases, the problem solved. If the races happen between different blocks, 
        // the result has to be done by two-passes, first pass to traverse depth buffer, second pass to find the closest one.
        if (p.z == depth_buffer[out_idx]) {
            output_image[out_idx * 3 + 0] = p.b;
            output_image[out_idx * 3 + 1] = p.g;
            output_image[out_idx * 3 + 2] = p.r;
        }
    }
}

// cpu interface part

// only for back projection from depth camera to depth camera's coordinate
void computeCameraSpace(const uint16_t* h_depth, const uint8_t* h_rgb, int width, int height, const float fx, const float fy, const float cx, const float cy)
{
    size_t img_size = width * height;

    // allocate memory
    uint16_t* d_depth;
    uint8_t* d_rgb;
    Point3D* d_points;

    cudaMalloc((void**)&d_depth, img_size * sizeof(uint16_t));
    cudaMalloc((void**)&d_rgb, img_size * 3 * sizeof(uint8_t));
    cudaMalloc((void**)&d_points, img_size * sizeof(Point3D));

    // move data to device
    cudaMemcpy(d_depth, h_depth, img_size * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rgb, h_rgb, img_size * 3 * sizeof(uint8_t), cudaMemcpyHostToDevice);

    // configure kernel
    dim3 blockSize(16, 16);
    dim3 gridSize(
        (width + blockSize.x - 1) / blockSize.x,
        (height + blockSize.y - 1) / blockSize.y
    );

    // run kernel
    backProjectToCameraSpaceKernel<<<gridSize, blockSize>>>(
        d_depth, d_rgb, d_points,
        width, height,
        fx, fy, cx, cy
    );

    // copy back to host
    std::vector<Point3D> h_points(img_size);
    cudaMemcpy(h_points.data(), d_points, img_size * sizeof(Point3D), cudaMemcpyDeviceToHost);

    // for debug
    // savePLY("output.ply", h_points);

    // release device memory
    cudaFree(d_depth);
    cudaFree(d_points);
    cudaFree(d_rgb);
}

// project depth image to camera space, and transform it to event camera's space using extrinsics
void transformAndCompute(const uint16_t* h_depth, const uint8_t* h_rgb, int width, int height, const float fx, const float fy, const float cx, const float cy, float extrinsic[4][4]) 
{
    size_t img_size = width * height;
    Point3D *d_src_points, *d_dst_points;
    uint16_t* d_depth;
    uint8_t* d_rgb;
    
    cudaMalloc(&d_src_points, img_size * sizeof(Point3D));
    cudaMalloc(&d_dst_points, img_size * sizeof(Point3D));
    cudaMalloc(&d_depth, img_size * sizeof(uint16_t));
    cudaMalloc(&d_rgb, img_size * 3 * sizeof(uint8_t));

    cudaMemcpyToSymbol(c_extrinsic, extrinsic, sizeof(float) * 16);

    cudaMemcpy(d_depth, h_depth, img_size * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rgb, h_rgb, img_size * 3 * sizeof(uint8_t), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );

    backProjectToCameraSpaceKernel<<<grid, block>>>(d_depth, d_rgb, d_src_points, width, height, fx, fy, cx, cy);

    int total_points = width * height;
    int threads_per_block = 256;
    int blocks_per_grid = (total_points + threads_per_block - 1) / threads_per_block;
    transformPointsKernel<<<blocks_per_grid, threads_per_block>>>(d_src_points, d_dst_points, total_points);

    std::vector<Point3D> h_points(img_size);
    cudaMemcpy(h_points.data(), d_dst_points, img_size * sizeof(Point3D), cudaMemcpyDeviceToHost);

    std::vector<Point3D> src_points(img_size);
    cudaMemcpy(src_points.data(), d_src_points, img_size * sizeof(Point3D), cudaMemcpyDeviceToHost);

    // for debug
    // savePLY("transformed_cloud.ply", h_points);
    // savePLY("output.ply", src_points);

    cudaFree(d_src_points); 
    cudaFree(d_dst_points); 
    cudaFree(d_depth); 
    cudaFree(d_rgb);
}

// from rgbd to event pixel space
void alignDepthToEvent(
    const uint16_t* h_depth,
    const uint8_t* h_rgb,
    int src_w, int src_h,
    const float src_fx, const float src_fy, const float src_cx, const float src_cy, 
    float extrinsic[4][4],
    int dst_w, int dst_h,
    const float dst_fx, const float dst_fy, const float dst_cx, const float dst_cy,
    uint8_t* h_out_pixels // output pixels, a CPU memory pointer, which needs to be allocated before calling this function
) {
    size_t src_size = src_w * src_h;
    size_t dst_size = dst_w * dst_h;

    // allocatae memory on GPU
    uint16_t* d_depth;
    uint8_t* d_rgb;
    Point3D *d_src_points, *d_dst_points;
    float* d_depth_buffer;
    uint8_t* d_out_img;

    cudaMalloc(&d_depth, src_size * sizeof(uint16_t));
    cudaMalloc(&d_rgb, src_size * 3);
    cudaMalloc(&d_src_points, src_size * sizeof(Point3D));
    cudaMalloc(&d_dst_points, src_size * sizeof(Point3D));
    cudaMalloc(&d_depth_buffer, dst_size * sizeof(float));
    cudaMalloc(&d_out_img, dst_size * 3);

    // copy data to device
    cudaMemcpy(d_depth, h_depth, src_size * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rgb, h_rgb, src_size * 3, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(c_extrinsic, extrinsic, sizeof(float) * 16);

    // init depth buffer, and the output image
    std::vector<float> h_inf(dst_size, FLT_MAX);
    cudaMemcpy(d_depth_buffer, h_inf.data(), dst_size * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_out_img, 0, dst_size * 3);

    // configure kernel
    dim3 block2D(16, 16);
    dim3 grid2D((src_w + block2D.x - 1) / block2D.x, (src_h + block2D.y - 1) / block2D.y);
    int total_points = src_w * src_h;
    int threads1D = 256;
    dim3 block1D((total_points + threads1D - 1) / threads1D);

    // kernel launching
    backProjectToCameraSpaceKernel<<<grid2D, block2D>>>(
        d_depth,
        d_rgb,
        d_src_points,
        src_w, src_h,
        src_fx, src_fy, src_cx, src_cy
    );

    transformPointsKernel<<<block1D, threads1D>>>(
        d_src_points,
        d_dst_points,
        total_points
    );

    projectWithZBufferKernel<<<block1D, threads1D>>>(
        d_dst_points, d_depth_buffer, d_out_img, total_points,
        dst_w, dst_h, dst_fx, dst_fy, dst_cx, dst_cy
    );
    
    // copy the result back to host
    cudaMemcpy(h_out_pixels, d_out_img, dst_size * 3, cudaMemcpyDeviceToHost);

    // release memory
    cudaFree(d_depth); cudaFree(d_rgb);
    cudaFree(d_src_points); cudaFree(d_dst_points);
    cudaFree(d_depth_buffer); cudaFree(d_out_img);
}







