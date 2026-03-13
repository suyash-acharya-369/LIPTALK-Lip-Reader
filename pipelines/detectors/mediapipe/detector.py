#! /usr/bin/env python
# -*- coding: utf-8 -*-

import torchvision
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import cv2
import numpy as np

class LandmarksDetector:
    def __init__(self):
        model_path = os.path.join(os.getcwd(), "face_detector.tflite")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Mediapipe model not found at {model_path}. Please run download_model.py first.")
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        # Use short range detector as default (model_selection=0 in legacy)
        self.options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.5)
        self.detector = vision.FaceDetector.create_from_options(self.options)

    def __call__(self, filename):
        video_frames = torchvision.io.read_video(filename, pts_unit='sec')[0].numpy()
        landmarks = self.detect(video_frames)
        assert any(l is not None for l in landmarks), "Cannot detect any frames in the video"
        return landmarks

    def detect(self, video_frames):
        landmarks = []
        for frame in video_frames:
            # Convert frame to Mediapipe Image format
            # Frame is expected to be [H, W, C] in RGB
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            results = self.detector.detect(mp_image)
            
            if not results.detections:
                landmarks.append(None)
                continue
            
            # Find the largest face
            max_id, max_size = 0, 0
            ih, iw, ic = frame.shape
            
            for idx, detection in enumerate(results.detections):
                bbox = detection.bounding_box
                bbox_size = bbox.width + bbox.height
                if bbox_size > max_size:
                    max_id, max_size = idx, bbox_size
            
            # Extract keypoints from the largest face
            # FaceDetector (BlazeFace) provides 6 keypoints:
            # 0: right_eye, 1: left_eye, 2: nose_tip, 3: mouth_center, 4: right_ear, 5: left_ear
            # The original code uses 0, 1, 2, 3
            target_detection = results.detections[max_id]
            lmx = []
            for kp_idx in range(4):
                kp = target_detection.keypoints[kp_idx]
                lmx.append([int(kp.x * iw), int(kp.y * ih)])
            
            landmarks.append(np.array(lmx))
        return landmarks
