---
title: 在 RK3588 上部署 YOLOv5：从模型转换到 ROS 相机推理
published: 2026-12-02
image: "./cover.webp"
description: 记录 YOLOv5 从 PyTorch 导出 ONNX、转换 RKNN，再接入 ROS 摄像头的过程，附 C++、Python 示例和 NPU 负载记录。
tags: [RK3588, RKNN, YOLOv5, ROS]
category: 嵌入式开发
draft: false
---

我想让 RK3588 直接处理 ROS 摄像头发来的画面。这块板子集成了 6 TOPS 的 NPU。我先在电脑上把训练好的 `best.pt` 导出为 ONNX，再用 RKNN-Toolkit2 转成板端可加载的 `best.rknn`。板端接收到一帧图像后，就能用 NPU 做推理，再把输出还原成检测框。[Firefly 开发板 NPU 使用文档](https://wiki.t-firefly.com/zh_CN/ROC-RK3588-PC/usage_npu.html)

## 在电脑上导出 ONNX

这份 YOLOv5 工程把检测框解码放在板端。导出前先备份检测头原有的 `forward` 方法，继续训练时需要恢复它。下面是修改前的代码。

```python
    def forward(self, x):
        """Processes input through YOLOv5 layers, altering shape for detection: `x(bs, 3, ny, nx, 85)`."""
        z = []  # inference output
        for i in range(self.nl):
            x[i] = self.m[i](x[i])  # conv
            bs, _, ny, nx = x[i].shape  # x(bs,255,20,20) to x(bs,3,20,20,85)
            x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

            if not self.training:  # inference
                if self.dynamic or self.grid[i].shape[2:4] != x[i].shape[2:4]:
                    self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)

                if isinstance(self, Segment):  # (boxes + masks)
                    xy, wh, conf, mask = x[i].split((2, 2, self.nc + 1, self.no - self.nc - 5), 4)
                    xy = (xy.sigmoid() * 2 + self.grid[i]) * self.stride[i]  # xy
                    wh = (wh.sigmoid() * 2) ** 2 * self.anchor_grid[i]  # wh
                    y = torch.cat((xy, wh, conf.sigmoid(), mask), 4)
                else:  # Detect (boxes only)
                    xy, wh, conf = x[i].sigmoid().split((2, 2, self.nc + 1), 4)
                    xy = (xy * 2 + self.grid[i]) * self.stride[i]  # xy
                    wh = (wh * 2) ** 2 * self.anchor_grid[i]  # wh
                    y = torch.cat((xy, wh, conf), 4)
                z.append(y.view(bs, self.na * nx * ny, self.no))

        return x if self.training else (torch.cat(z, 1),) if self.export else (torch.cat(z, 1), x)
```

导出时保留各尺度的卷积输出，并在返回前执行一次 `sigmoid`。

```python
  def forward(self,x):
        z = []
        for i in range(self.nl):
            # x[i] = self.m[i](x[i])
            x[i] = torch.sigmoid(self.m[i](x[i]))
        return x
```

在 YOLOv5 工程目录运行导出脚本，输入尺寸设为 640 × 640，批量大小设为 1。

```bash
python export.py --weights best.pt --img 640 --batch 1 --include onnx
```

导出后得到 `best.onnx`。

## 将 ONNX 转成 RKNN
我在单独的 Conda 环境中运行 RKNN-Toolkit2。下面保留了实验使用的工具包，也可以从[瑞芯微工具仓库](https://github.com/airockchip/rknn-toolkit2)选择对应版本。

[rknn-toolkit2.zip](https://hitwhlc.yuque.com/attachments/yuque/0/2025/zip/48891814/1742302424665-0fd1c693-b4a1-4891-b114-55e76795ddb6.zip)

在示例目录 `examples/onnx/yolov5` 中编辑 `test.py`。`ONNX_MODEL` 和 `RKNN_MODEL` 分别是输入和输出模型的路径，`IMG_PATH` 是测试图。`DATASET` 指向量化校准列表，`CLASSES` 的类别和顺序应与训练时一致。

![转换脚本中的模型路径、校准数据与类别](./conversion-settings.png)

运行示例后，检查 640 × 640 输入下的检测结果，再把生成的 RKNN 模型复制到板端。

## 在板端接入 ROS 摄像头
板端有两种调用方式。C++ 示例使用 RKNN Runtime，Python 示例在 Miniconda 环境中使用 RKNN-Toolkit-Lite2。

[rknn-toolkit-lite2.zip](https://hitwhlc.yuque.com/attachments/yuque/0/2025/zip/48891814/1742302607328-febe3705-c716-4dae-9704-88d0687629a5.zip)

### 从文件加载模型

```cpp
unsigned char *load_model(const char *filename, int *model_size)
    {
        FILE *fp = fopen(filename, "rb");
        if (!fp)
        {
            ROS_ERROR("Failed to open model file: %s", filename);
            return nullptr;
        }

        fseek(fp, 0, SEEK_END);
        *model_size = ftell(fp);
        unsigned char *data = (unsigned char *)malloc(*model_size);
        fseek(fp, 0, SEEK_SET);
        fread(data, 1, *model_size, fp);
        fclose(fp);

        return data;
    }
```

### 初始化 NPU 并查询输入输出属性

```cpp
 int init_rknn()
    {
        // 加载模型
        int model_size = 0;
        unsigned char *model_data = load_model(model_path_.c_str(), &model_size);
        if (!model_data)
        {
            ROS_ERROR("Failed to load model.");
            return -1;
        }

        // 初始化 RKNN 上下文
        int ret = rknn_init(&ctx_, model_data, model_size, 0, nullptr);
        if (ret < 0)
        {
            ROS_ERROR("rknn_init failed: ret=%d", ret);
            return -1;
        }

        // 设置 NPU 核心
        rknn_core_mask core_mask = RKNN_NPU_CORE_1;  // 绑定到 NPU 核心 1
        ret = rknn_set_core_mask(ctx_, core_mask);
        if (ret < 0)
        {
            ROS_ERROR("rknn_set_core_mask failed: ret=%d", ret);
            return -1;
        }

        // 查询模型输入输出属性
        rknn_input_output_num io_num;
        ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
        if (ret < 0)
        {
            ROS_ERROR("rknn_query failed: ret=%d", ret);
            return -1;
        }

        // 设置输入输出张量属性
        input_attrs_ = (rknn_tensor_attr *)calloc(io_num.n_input, sizeof(rknn_tensor_attr));
        output_attrs_ = (rknn_tensor_attr *)calloc(io_num.n_output, sizeof(rknn_tensor_attr));

        for (int i = 0; i < io_num.n_input; i++)
        {
            input_attrs_[i].index = i;
            ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &(input_attrs_[i]), sizeof(rknn_tensor_attr));
        }

        for (int i = 0; i < io_num.n_output; i++)
        {
            output_attrs_[i].index = i;
            ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs_[i]), sizeof(rknn_tensor_attr));
        }

        return 0;
    }
```

### 检查 ROS 摄像头话题

先订阅 `/usb_cam/image_raw` 并显示画面。这样可以在接入模型前确认相机取帧正常。

```cpp
#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <sensor_msgs/Image.h>

// 全局变量，用于存储从 ROS 话题中获取的图像
cv::Mat ros_frame;

// 图像回调函数
void imageCallback(const sensor_msgs::ImageConstPtr &msg)
{
  try
  {
    // 将 ROS 图像消息转换为 OpenCV 图像
    ros_frame = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
  }
  catch (cv_bridge::Exception &e)
  {
    ROS_ERROR("Could not convert from '%s' to 'bgr8'.", msg->encoding.c_str());
    return;
  }
}

int main(int argc, char **argv)
{
  // 初始化 ROS 节点
  ros::init(argc, argv, "camera_subscriber");
  ros::NodeHandle nh;

  // 创建图像传输对象
  image_transport::ImageTransport it(nh);

  // 订阅 /usb_cam/image_raw 话题
  image_transport::Subscriber image_sub = it.subscribe("/usb_cam/image_raw", 1, imageCallback);

  // 创建 OpenCV 窗口
  cv::namedWindow("Camera Image", cv::WINDOW_NORMAL);

  // 设置循环频率
  ros::Rate loop_rate(30);

  while (ros::ok())
  {
    // 检查是否接收到图像
    if (!ros_frame.empty())
    {
      // 显示图像
      cv::imshow("Camera Image", ros_frame);

      // 按下 'q' 键退出
      if (cv::waitKey(1) == 'q')
      {
        break;
      }
    }

    // 处理 ROS 回调
    ros::spinOnce();

    // 按照设定的频率休眠
    loop_rate.sleep();
  }

  // 关闭 OpenCV 窗口
  cv::destroyAllWindows();

  return 0;
}
```

## RKNN Runtime 接口速查
`rknn_init` 根据模型数据创建推理上下文。

![初始化上下文](./init.png)

`rknn_query` 可以查询模型输入输出信息、逐层运行时间、模型推理的总时间、SDK版本、内存占用信息、用户自定义字符串等信息。

![查询模型属性](./query.png)

![查询参数参考](./query-options.png)

`rknn_inputs_set`可以设置模型的输入数据。该函数能够支持多个输入，其中每个输入是 rknn_input 结构体对象，在传入之前用户需要设置该对象。

![设置输入张量](./inputs-set.png)

例：

![模型输入示例](./inputs-example.png)

`rknn_run` 将执行一次模型推理，调用之前需要先通过 rknn_inputs_set 函数或者零拷贝的接口设置输入数据。

![执行模型推理](./run.png)

`rknn_outputs_get`可以获取模型推理的输出数据。该函数能够一次获取多个输出数据。 其中每个输出是 rknn_output 结构体对象，在函数调用之前需要依次创建并设置每个 rknn_output 对象

![获取输出张量](./outputs-get.png)

![输出参数参考](./outputs-example.png)

`rknn_outputs_release`函数将释放 rknn_outputs_get 函数得到的输出的相关资源。 

![释放输出资源](./release.png)

`rknn_destroy`将释放传入的 rknn_context 及其相关资源。

![销毁模型上下文](./destroy.png)

## C++ 推理节点

以下是原工程的代码片段，依赖工程内的头文件和模型。复用时需要对齐模型路径、输入尺寸和类别数。

[04_Rockchip_RKNPU_API_Reference_RKNNRT_V2.3.0_CN.pdf](https://hitwhlc.yuque.com/attachments/yuque/0/2025/pdf/48891814/1742989198897-cfd1f7eb-bf7a-4a27-8014-645bc0c6c277.pdf)

处理函数

```cpp
static void dump_tensor_attr(rknn_tensor_attr *attr)
{
    std::string shape_str = attr->n_dims < 1 ? "" : std::to_string(attr->dims[0]);
    for (int i = 1; i < attr->n_dims; ++i)
    {
        shape_str += ", " + std::to_string(attr->dims[i]);
    }

    // printf("  index=%d, name=%s, n_dims=%d, dims=[%s], n_elems=%d, size=%d, w_stride = %d, size_with_stride=%d, fmt=%s, "
    //        "type=%s, qnt_type=%s, "
    //        "zp=%d, scale=%f\n",
    //        attr->index, attr->name, attr->n_dims, shape_str.c_str(), attr->n_elems, attr->size, attr->w_stride,
    //        attr->size_with_stride, get_format_string(attr->fmt), get_type_string(attr->type),
    //        get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

static unsigned char *load_data(FILE *fp, size_t ofst, size_t sz)
{
    unsigned char *data;
    int ret;

    data = NULL;

    if (NULL == fp)
    {
        return NULL;
    }

    ret = fseek(fp, ofst, SEEK_SET);
    if (ret != 0)
    {
        printf("blob seek failure.\n");
        return NULL;
    }

    data = (unsigned char *)malloc(sz);
    if (data == NULL)
    {
        printf("buffer malloc failure.\n");
        return NULL;
    }
    ret = fread(data, 1, sz, fp);
    return data;
}

static unsigned char *load_model(const char *filename, int *model_size)
{
    FILE *fp;
    unsigned char *data;

    fp = fopen(filename, "rb");
    if (NULL == fp)
    {
        printf("Open file %s failed.\n", filename);
        return NULL;
    }

    fseek(fp, 0, SEEK_END);
    int size = ftell(fp);

    data = load_data(fp, 0, size);

    fclose(fp);

    *model_size = size;
    return data;
}
```

### 节点主体

```cpp
#include <stdio.h>
#include <memory>
#include <sys/time.h>
#include <ros/ros.h>
#include <std_msgs/Float32MultiArray.h>
// #include <sensor_msgs/

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>

#include "rkpt.hpp"
#include "rknnPool.hpp"

#include "preprocess.h"
#include "common.h"

#include "opencv2/core/core.hpp"
#include "opencv2/highgui/highgui.hpp"
#include "opencv2/imgproc/imgproc.hpp"

#include "coreNum.hpp"
#include "rkpt.hpp"


class RKNNCameraInference
{
public:
    RKNNCameraInference(ros::NodeHandle &nh, const std::string &model_path)
        : nh_(nh), model_path_(model_path)
    {
        // 初始化 RKNN 上下文
        if (init_rknn() != 0)
        {
            ROS_ERROR("Failed to initialize RKNN context.");
            exit(-1);
        }

        // 初始化摄像头
        // 发布推理结果话题
        result_pub_ = nh_.advertise<std_msgs::Float32MultiArray>("/inference_result", 10);
    }

    void imagecallback(const sensor_msgs::ImageConstPtr &msg)
    {
        ros_frame = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
        cv::Mat img_RGB;
        cv::cvtColor(ros_frame, img_RGB, cv::COLOR_BGR2RGB);


        rknn_input inputs[1];
        memset(inputs, 0, sizeof(inputs));
        inputs[0].index = 0;
        inputs[0].type = RKNN_TENSOR_UINT8;  // 输入数据类型
        inputs[0].size = width*height*channel;  // 输入数据大小
        inputs[0].fmt = RKNN_TENSOR_NHWC;  // 输入数据格式


        BOX_RECT pads;
        memset(&pads, 0, sizeof(BOX_RECT));
        cv::Size target_size(width, height);
        cv::Mat resized_img(target_size.height, target_size.width, CV_8UC3);

        float scale_w = (float)target_size.width / img_RGB.cols;
        float scale_h = (float)target_size.height / img_RGB.rows;

        if (img_RGB.cols != width || img_RGB.rows != height)
        {
            // rga
            rga_buffer_t src;
            rga_buffer_t dst;
            memset(&src, 0, sizeof(src));
            memset(&dst, 0, sizeof(dst));
            int ret = resize_rga(src, dst, img_RGB, resized_img, target_size);
            if (ret != 0)
            {
                fprintf(stderr, "resize with rga error\n");
            }

            // // opencv
            // float min_scale = std::min(scale_w, scale_h);
            // scale_w = min_scale;
            // scale_h = min_scale;
            // letterbox(img, resized_img, pads, min_scale, target_size);

            inputs[0].buf = resized_img.data;
        }
        else
        {
            inputs[0].buf = img_RGB.data;
        }
        // 设置输入张量

        // 执行推理
        int ret = rknn_inputs_set(ctx_, 1, inputs);
        if (ret < 0)
        {
            ROS_ERROR("rknn_inputs_set failed: ret=%d", ret);
            return;
        }



        // 获取输出张量
        rknn_output outputs[io_num.n_output];
        memset(outputs, 0, sizeof(outputs));
        for (int i = 0; i < io_num.n_output; i++)
        {
            outputs[i].want_float = 0;
        }

        // 模型推理
        ret = rknn_run(ctx_, NULL);
        if (ret < 0)
        {
            ROS_ERROR("rknn_run failed: ret=%d", ret);
            return;
        }



        ret = rknn_outputs_get(ctx_, io_num.n_output, outputs, NULL);
        if (ret < 0)
        {
            ROS_ERROR("rknn_outputs_get failed: ret=%d", ret);
            return;
        }


        std::vector<float> out_scales;
        std::vector<int32_t> out_zps;
        for (int i = 0; i < io_num.n_output; ++i)
        {
            out_scales.push_back(output_attrs_[i].scale);
            out_zps.push_back(output_attrs_[i].zp);
        }

        // post_process((int8_t *)outputs[0].buf, (int8_t *)outputs[1].buf, (int8_t *)outputs[2].buf, height, width,
        //              0.45, 0.45, pads, scale_w, scale_h, out_zps, out_scales, &detect_result_group);

        // //detect_result_group.cur_frame_id = cur_frame_id;
        // detect_result_group.cur_img = ros_frame.clone();

        DetectResultsGroup detect_result_group;
        post_process((int8_t *)outputs[0].buf, (int8_t *)outputs[1].buf, (int8_t *)outputs[2].buf,
                height, width, 0.75, 0.01, pads, scale_w, scale_h,
                out_zps, out_scales, &detect_result_group);

    // 可视化处理
        if (1) {
            cv::Mat visualization_img_ = ros_frame.clone();  // 使用原始图像

            // 绘制检测框和标签
            for (const auto &det : detect_result_group.dets) {
                cv::Rect box = det.box;
                //std::string label = class_names_[det.det_name] + ": " + std::to_string(det.score).substr(0, 4);

                // 绘制矩形框
                cv::rectangle(visualization_img_, box, cv::Scalar(0, 255, 0), 2);

                // 绘制标签背景
                // int baseline;
                // cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
                // cv::rectangle(visualization_img_,
                //          cv::Point(box.x, box.y - text_size.height - 5),
                //          cv::Point(box.x + text_size.width, box.y),
                //          cv::Scalar(0, 255, 0), -1);

                // // 绘制文本
                // cv::putText(visualization_img_, label,
                //        cv::Point(box.x, box.y - 5),
                //        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
            }

        // 显示FPS（示例）
            auto current_time = std::chrono::system_clock::now();
            static auto last_time = current_time;
            float fps = 1e6 / std::chrono::duration_cast<std::chrono::microseconds>(current_time - last_time).count();
            last_time = current_time;

            cv::putText(visualization_img_, "FPS: " + std::to_string(fps).substr(0, 4),
                   cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);

            // 显示窗口
            cv::imshow("RKNN Detection Results", visualization_img_);
            cv::waitKey(1);
        }


        ret = rknn_outputs_release(ctx_, io_num.n_output, outputs);


    //     if (!results_group.cur_img.empty())
    //   {
    //     // for (const auto &res : results_group.dets)
    //     // {
    //     //   int center_x = res.box.x + res.box.width / 2;
    //     //   int center_y = res.box.y + res.box.height / 2;

    //     //   int offset_center_x = center_x - width / 2;
    //     //   int offset_center_y = center_y - height / 2;

    //     //   // printf("name: %s, x: %d, y: %d, width: %d, height: %d\n", res.det_name.c_str(), offset_center_x, offset_center_y, res.box.width, res.box.height);

    //     //   msg.layout.dim[0].size = 2;
    //     //   msg.layout.dim[0].stride = 2;
    //     //   msg.layout.dim[0].label = "light center coordinate";
    //     //   msg.data[0] = offset_center_x;
    //     //   msg.data[1] = offset_center_y;
    //     //   msg.data[2] = 1;

    //     //   // ROS_INFO("published: [%d %d]", msg.data[0], msg.data[1]);
    //   }


    }



    ~RKNNCameraInference()
    {
        // 释放 RKNN 上下文
        if (ctx_)
        {
            rknn_destroy(ctx_);
        }
    }

private:
    // 初始化 RKNN 上下文
    int init_rknn()
    {
        // 加载模型
        int model_size = 0;
        unsigned char *model_data = load_model(model_path_.c_str(), &model_size);
        if (!model_data)
        {
            ROS_ERROR("Failed to load model.");
            return -1;
        }

        // 初始化 RKNN 上下文
        int ret = rknn_init(&ctx_, model_data, model_size, 0, nullptr);
        if (ret < 0)
        {
            ROS_ERROR("rknn_init failed: ret=%d", ret);
            return -1;
        }

        // 设置 NPU 核心
        ret = rknn_set_core_mask(ctx_, RKNN_NPU_CORE_1);
        if (ret < 0)
        {
            ROS_ERROR("rknn_set_core_mask failed: ret=%d", ret);
            return -1;
        }

        // 查询模型输入输出属性

        ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
        if (ret < 0)
        {
            ROS_ERROR("rknn_query failed: ret=%d", ret);
            return -1;
        }

        // 设置输入输出张量属性
        input_attrs_ = (rknn_tensor_attr *)calloc(io_num.n_input, sizeof(rknn_tensor_attr));
        output_attrs_ = (rknn_tensor_attr *)calloc(io_num.n_output, sizeof(rknn_tensor_attr));

        for (int i = 0; i < io_num.n_input; i++)
        {
            input_attrs_[i].index = i;
            ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &(input_attrs_[i]), sizeof(rknn_tensor_attr));
        }

        for (int i = 0; i < io_num.n_output; i++)
        {
            output_attrs_[i].index = i;
            ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs_[i]), sizeof(rknn_tensor_attr));
        }


        if (input_attrs_[0].fmt == RKNN_TENSOR_NCHW)
        {
            // printf("model is NCHW input fmt\n");
            channel = input_attrs_[0].dims[1];
            height = input_attrs_[0].dims[2];
            width = input_attrs_[0].dims[3];
        }
        else
        {
            // printf("model is NHWC input fmt\n");
            height = input_attrs_[0].dims[1];
            width = input_attrs_[0].dims[2];
            channel = input_attrs_[0].dims[3];
        }



        return 0;
    }


    // 加载模型
    unsigned char *load_model(const char *filename, int *model_size)
    {
        FILE *fp = fopen(filename, "rb");
        if (!fp)
        {
            ROS_ERROR("Failed to open model file: %s", filename);
            return nullptr;
        }

        fseek(fp, 0, SEEK_END);
        *model_size = ftell(fp);
        unsigned char *data = (unsigned char *)malloc(*model_size);
        fseek(fp, 0, SEEK_SET);
        fread(data, 1, *model_size, fp);
        fclose(fp);

        return data;
    }

private:
    ros::NodeHandle nh_;
    ros::Publisher result_pub_;
    ros::Timer timer_;
    ros::Subscriber im_sub = nh_.subscribe("/usb_cam/image_raw", 1, &RKNNCameraInference::imagecallback, this);
    cv::Mat ros_frame;
    std::vector<std::string> class_names_ = {
        "Rcar","Bcar", /* 其他类别... */
    };


    rknn_input_output_num io_num;
    std::string model_path_;
    rknn_context ctx_;
    rknn_tensor_attr *input_attrs_;
    rknn_tensor_attr *output_attrs_;
    int width,height,channel;

};

int main(int argc, char **argv)
{
    ros::init(argc, argv, "rknn_camera_inference_node");
    ros::NodeHandle nh("~");

    std::string model_path = "/home/duzhong/dzacs/src/rknn_pt/model/best.rknn";

    // 仅用于文件操作
    FILE *fp = fopen(model_path.c_str(), "rb");
    if (!fp) {
        ROS_ERROR("Failed to open model file: %s", model_path.c_str());
        return -1;
    }

    // nh.param<std::string>("model_path", model_path, "default_model.rknn");

    RKNNCameraInference rknn_camera_inference(nh, model_path);

    ros::spin();
    return 0;
}
```

### 检测框后处理
`process`函数处理模型输出结果（每个网格），根据置信度做筛选，做出类别处理

```cpp
static int process(int8_t *input, int *anchor, int grid_h, int grid_w, int height, int width, int stride,
                   std::vector<float> &boxes, std::vector<float> &objProbs, std::vector<int> &classId, float threshold,
                   int32_t zp, float scale)
{
  int validCount = 0;
  int grid_len = grid_h * grid_w;
  int8_t thres_i8 = qnt_f32_to_affine(threshold, zp, scale);
  for (int a = 0; a < 3; a++)
  {
    for (int i = 0; i < grid_h; i++)
    {
      for (int j = 0; j < grid_w; j++)
      {
        int8_t box_confidence = input[(PROP_BOX_SIZE * a + 4) * grid_len + i * grid_w + j];
        if (box_confidence >= thres_i8)
        {
          int offset = (PROP_BOX_SIZE * a) * grid_len + i * grid_w + j;
          int8_t *in_ptr = input + offset;
          float box_x = (deqnt_affine_to_f32(*in_ptr, zp, scale)) * 2.0 - 0.5;
          float box_y = (deqnt_affine_to_f32(in_ptr[grid_len], zp, scale)) * 2.0 - 0.5;
          float box_w = (deqnt_affine_to_f32(in_ptr[2 * grid_len], zp, scale)) * 2.0;
          float box_h = (deqnt_affine_to_f32(in_ptr[3 * grid_len], zp, scale)) * 2.0;
          box_x = (box_x + j) * (float)stride;
          box_y = (box_y + i) * (float)stride;
          box_w = box_w * box_w * (float)anchor[a * 2];
          box_h = box_h * box_h * (float)anchor[a * 2 + 1];
          box_x -= (box_w / 2.0);
          box_y -= (box_h / 2.0);

          int8_t maxClassProbs = in_ptr[5 * grid_len];//找出概率最大的类别
          int maxClassId = 0;
          for (int k = 1; k < OBJ_CLASS_NUM; ++k)
          {
            int8_t prob = in_ptr[(5 + k) * grid_len];
            if (prob > maxClassProbs)
            {
              maxClassId = k;
              maxClassProbs = prob;
            }
          }
          if (maxClassProbs > thres_i8)
          {
            objProbs.push_back((deqnt_affine_to_f32(maxClassProbs, zp, scale)) * (deqnt_affine_to_f32(box_confidence, zp, scale)));
            classId.push_back(maxClassId);
            validCount++;
            boxes.push_back(box_x);
            boxes.push_back(box_y);
            boxes.push_back(box_w);
            boxes.push_back(box_h);
          }
        }
      }
    }
  }
  return validCount;
}
```

## Python 推理节点

这一版将相机图像等比缩放并补边至 640 × 640，转换为 RGB 后送入 RKNNLite，再对三个尺度的输出解码、按类别做 NMS，并绘制检测框。

**注意检测头的输出。** 下面的后处理示例会调用 `sigmoid`。如果使用前文已执行 `sigmoid` 的导出版本，应直接使用已激活的分量，避免重复计算。运行时也要将模型路径和类别列表改成自己的。
```python
#!/usr/bin/env python3
import rospy
from std_msgs.msg import String
from rknnlite.api import RKNNLite
import time
import numpy as np
import cv2
from rknnlite.api import RKNNLite
import logging
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
#import image_transpor
# 方法2：完全禁用 ROS 的默认日志配置
rospy.core.configure_logging = lambda *args, **kwargs: None  # 跳过 ROS 的配置
logging.basicConfig(level=logging.INFO)  # 手动设置 Python 日志


RKNN_MODEL = '/home/duzhong/dzacs/src/rknn_pt/model/best.rknn'

QUANTIZE_ON = True

OBJ_THRESH = 0.60
NMS_THRESH = 0.10
IMG_SIZE = 640

CLASSES = ("wrench","soldering_iron","electrodrill","tape_measure","screwdriver","pliers","oscillograph","multimeter","printer","keyboard",
"mobile_phone","mouse","headphones","monitor","speaker")



def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def xywh2xyxy(x):
    # Convert [x, y, w, h] to [x1, y1, x2, y2]
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y


def process(input, mask, anchors):

    anchors = [anchors[i] for i in mask]
    grid_h, grid_w = map(int, input.shape[0:2])

    box_confidence = sigmoid(input[..., 4])
    box_confidence = np.expand_dims(box_confidence, axis=-1)

    box_class_probs = sigmoid(input[..., 5:])

    box_xy = sigmoid(input[..., :2])*2 - 0.5

    col = np.tile(np.arange(0, grid_w), grid_w).reshape(-1, grid_w)
    row = np.tile(np.arange(0, grid_h).reshape(-1, 1), grid_h)
    col = col.reshape(grid_h, grid_w, 1, 1).repeat(3, axis=-2)
    row = row.reshape(grid_h, grid_w, 1, 1).repeat(3, axis=-2)
    grid = np.concatenate((col, row), axis=-1)
    box_xy += grid
    box_xy *= int(IMG_SIZE/grid_h)

    box_wh = pow(sigmoid(input[..., 2:4])*2, 2)
    box_wh = box_wh * anchors

    box = np.concatenate((box_xy, box_wh), axis=-1)

    return box, box_confidence, box_class_probs


def filter_boxes(boxes, box_confidences, box_class_probs):
    """Filter boxes with box threshold. It's a bit different with origin yolov5 post process!
    # Arguments
        boxes: ndarray, boxes of objects.
        box_confidences: ndarray, confidences of objects.
        box_class_probs: ndarray, class_probs of objects.
    # Returns
        boxes: ndarray, filtered boxes.
        classes: ndarray, classes for boxes.
        scores: ndarray, scores for boxes.
    """
    boxes = boxes.reshape(-1, 4)
    box_confidences = box_confidences.reshape(-1)
    box_class_probs = box_class_probs.reshape(-1, box_class_probs.shape[-1])

    _box_pos = np.where(box_confidences >= OBJ_THRESH)
    boxes = boxes[_box_pos]
    box_confidences = box_confidences[_box_pos]
    box_class_probs = box_class_probs[_box_pos]

    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)
    _class_pos = np.where(class_max_score >= OBJ_THRESH)

    boxes = boxes[_class_pos]
    classes = classes[_class_pos]
    scores = (class_max_score* box_confidences)[_class_pos]

    return boxes, classes, scores


def nms_boxes(boxes, scores):
    """Suppress non-maximal boxes.
    # Arguments
        boxes: ndarray, boxes of objects.
        scores: ndarray, scores of objects.
    # Returns
        keep: ndarray, index of effective boxes.
    """
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    keep = np.array(keep)
    return keep


def yolov5_post_process(input_data):
    masks = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    anchors = [[10, 13], [16, 30], [33, 23], [30, 61], [62, 45],
               [59, 119], [116, 90], [156, 198], [373, 326]]



    boxes, classes, scores = [], [], []
    for input, mask in zip(input_data, masks):
        b, c, s = process(input, mask, anchors)
        b, c, s = filter_boxes(b, c, s)
        boxes.append(b)
        classes.append(c)
        scores.append(s)

    boxes = np.concatenate(boxes)
    boxes = xywh2xyxy(boxes)
    classes = np.concatenate(classes)
    scores = np.concatenate(scores)

    nboxes, nclasses, nscores = [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        c = classes[inds]
        s = scores[inds]

        keep = nms_boxes(b, s)

        nboxes.append(b[keep])
        nclasses.append(c[keep])
        nscores.append(s[keep])

    if not nclasses and not nscores:
        return None, None, None

    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)

    return boxes, classes, scores


def draw(image, boxes, scores, classes):
    """Draw the boxes on the image.
    # Argument:
        image: original image.
        boxes: ndarray, boxes of objects.
        classes: ndarray, classes of objects.
        scores: ndarray, scores of objects.
        all_classes: all classes name.
    """
    for box, score, cl in zip(boxes, scores, classes):
        top, left, right, bottom = box
        #print('class: {}, score: {}'.format(CLASSES[cl], score))
        #print('box coordinate left,top,right,down: [{}, {}, {}, {}]'.format(top, left, right, bottom))
        top = int(top)
        left = int(left)
        right = int(right)
        bottom = int(bottom)

        cv2.rectangle(image, (top, left), (right, bottom), (255, 0, 0), 2)
        cv2.putText(image, '{0}'.format(CLASSES[cl]),
                    (top, left - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2)


def letterbox(im, new_shape=(640, 640), color=(0, 0, 0)):
    # Resize and pad image while meeting stride-multiple constraints
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return im, ratio, (dw, dh)


class ImageProcessor:
    def __init__(self):
        self.bridge = CvBridge()
        self.rknn = RKNNLite()

        # 初始化RKNN模型
        print('--> Load RKNN model')
        ret = self.rknn.load_rknn(RKNN_MODEL)
        if ret != 0:
            print('Load RKNN model failed')
            exit(ret)

        ret = self.rknn.init_runtime(core_mask=0b0111)
        if ret != 0:
            print('Init runtime environment failed!')
            exit(ret)

        # 订阅摄像头话题
        self.image_sub = rospy.Subscriber("/usb_cam/image_raw", Image, self.image_callback)
        self.fps = 0.0
        self.last_time = time.time()

    def image_callback(self, msg):
        try:
            # 将ROS图像消息转换为OpenCV格式
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")

            # 处理图像
            t1 = time.time()
            img, ratio, (dw, dh) = letterbox(cv_image, new_shape=(IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = np.expand_dims(img, 0)

            # 推理
            outputs = self.rknn.inference(inputs=[img])

            # 后处理 (与原有代码相同)
            input0_data = outputs[0].reshape([3, -1] + list(outputs[0].shape[-2:]))
            input1_data = outputs[1].reshape([3, -1] + list(outputs[1].shape[-2:]))
            input2_data = outputs[2].reshape([3, -1] + list(outputs[2].shape[-2:]))

            input_data = [np.transpose(input0_data, (2, 3, 0, 1)),
                         np.transpose(input1_data, (2, 3, 0, 1)),
                         np.transpose(input2_data, (2, 3, 0, 1))]

            boxes, classes, scores = yolov5_post_process(input_data)

            # 绘制结果
            img_display = cv2.cvtColor(img[0], cv2.COLOR_RGB2BGR)
            if boxes is not None:
                draw(img_display, boxes, scores, classes)

            # 计算FPS
            self.fps = (self.fps + (1. / (time.time() - t1))) / 2
            rospy.loginfo("fps %f",self.fps)

            # 显示结果
            cv2.imshow("ROS Camera Detection", img_display)
            cv2.waitKey(1)

        except Exception as e:
            print(e)

if __name__ == '__main__':
    rospy.init_node('ob_node')
    processor = ImageProcessor()
    # try:
    rospy.spin()
    # except KeyboardInterrupt:
    #     print("Shutting down")

    cv2.destroyAllWindows()
```

## 查看 NPU 负载与频率
运行节点后，在板端另开终端查看各核心负载。

```bash
 sudo cat /sys/kernel/debug/rknpu/load
```

读取当前 NPU 频率。

```bash
cat /sys/class/devfreq/fdab0000.npu/cur_freq
```

下面是实验板上的调频命令。写入前先确认当前系统的节点路径、支持的频点和写权限。

```bash
echo userspace > /sys/class/devfreq/fdab0000.npu/governor
echo 1000000000 > /sys/kernel/debug/clk/clk_npu_dsu0/clk_rate
```

这次 Python 初测中，Core0 的瞬时负载为 **36%**，另外两个核心为 0%。截图右侧记录的帧率约为 **18–21 FPS**。另一份实现曾观察到 69% 的负载；两次测量的条件没有完整记录，不能据此比较推理速度。

![三个NPU核心的负载与ROS帧率日志](./npu-load.png)
