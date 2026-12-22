#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
__author__ = 'Roberto Valle'
__email__ = 'roberto.valle@upm.es'

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
import cv2
import numpy as np
from pcr_framework.src.annotations import GenericObject, PersonObject, GenericCategory
from pcr_framework.src.utils import load_geoimage, DepthMode, ChannelsMode
from pcr_framework.src.detection import Detection


class SSD16Detection(Detection):
    """
    Object detection using SSD algorithm
    """
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.model = None
        self.gpu = None
        self.width = 300
        self.height = 300
        self.ckpt = None
        self.mean = None
        self.std = None

    def parse_options(self, params):
        super().parse_options(params)
        import argparse
        parser = argparse.ArgumentParser(prog='SSD16Detection', add_help=False)
        parser.add_argument('--gpu', dest='gpu', type=int, action='append',
                            help='GPU ID (negative value indicates CPU).')
        args, unknown = parser.parse_known_args(params)
        print(parser.format_usage())
        self.gpu = args.gpu
        if self.database in ['coco', 'voc']:
            # The model was created with SSD framework using MobileNet like architecture as a backbone.
            # The model was first trained on the COCO dataset and was then fine-tuned on PASCAL VOC.
            self.ckpt = 'mobilenet.caffemodel'
            self.mean = (127.5, 127.5, 127.5)
            self.std = 0.007843
        else:
            # The model was created with SSD framework using ResNet-10 like architecture as a backbone.
            # The model was trained in Caffe framework on some huge and available online dataset.
            self.ckpt = 'res10_300x300_ssd.caffemodel'
            self.mean = (104.0, 177.0, 123.0)
            self.std = 1.0

    def train(self, anns_train, anns_valid):
        import caffe
        print('CPU mode' if -1 in self.gpu else 'GPU mode with devices ' + str(self.gpu))
        if -1 in self.gpu:
            caffe.set_mode_cpu()
        else:
            caffe.set_mode_gpu()
        # Create Caffe neural network
        print('Running solver ...')
        solver_file = os.path.join(self.path, 'data', self.database, 'solver.prototxt')
        solver = caffe.get_solver(solver_file)
        # Train from scratch vs Finetune from a previous net
        model_file = os.path.join(self.path, 'data', self.database, self.ckpt)
        if os.path.exists(model_file):
            solver.net.copy_from(model_file)
        solver.solve()

    def load(self, mode):
        from pcr_framework.src.constants import Modes
        # Set up a neural network to train
        print('Load model')
        proto_file = os.path.join(self.path, 'data', self.database, 'deploy.prototxt')
        model_file = os.path.join(self.path, 'data', self.database, self.ckpt)
        if mode is Modes.TEST:
            self.model = cv2.dnn.readNetFromCaffe(proto_file, model_file)

    def process(self, ann, pred):
        from pcr_framework.src.datasets import Database
        datasets = [subclass().get_names() for subclass in Database.__subclasses__()]
        idx = [datasets.index(subset) for subset in datasets if self.database in subset]
        categories = Database.__subclasses__()[idx[0]]().get_categories()
        for img_pred in pred.images:
            # Load image
            image, _ = load_geoimage(img_pred.filename, DepthMode.UBYTE, ChannelsMode.THREE)
            input_blob = cv2.dnn.blobFromImage(image, scalefactor=self.std, size=(self.width, self.height), mean=self.mean, swapRB=False, crop=False)
            self.model.setInput(input_blob, 'data')
            output = self.model.forward()
            # Save prediction
            for detection in output[0][0]:
                class_id = int(detection[1])
                confidence = float(detection[2])
                if class_id == 0:
                    continue
                obj = GenericObject() if self.database in ['coco', 'voc'] and class_id != 15 else PersonObject() 
                obj.bb = tuple((np.array(detection[3:7], dtype=float) * [image.shape[1], image.shape[0], image.shape[1], image.shape[0]]).tolist())
                obj.add_category(GenericCategory(label=categories[class_id if self.database in ['coco', 'voc'] else class_id-1], label_confidence=confidence))
                img_pred.add_object(obj)
