import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
cap = cv2.VideoCapture(0)# เปิดกล้อง
detector = HandDetector(maxHands=2) # สร้างตัวตรวจจับมือ
prevX, prevY, prevW, prevH = 0, 0, 0, 0
alpha = 0.5
imgsize = 300
while True: # โชว์ภาพ
    success, img = cap.read()
    hands, img = detector.findHands(img)
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']
        x = int(prevX * alpha + x * (1-alpha))
        y = int(prevY * alpha + y * (1-alpha))
        w = int(prevW * alpha + w * (1-alpha))
        h = int(prevH * alpha + h * (1-alpha))
        prevX, prevY, prevW, prevH = x, y, w, h
        # Crop มือ
        x1 = max(0, x - 20)
        y1 = max(0, y - 20)
        x2 = min(img.shape[1], x + w + 20)
        y2 = min(img.shape[0], y + h + 20)
        imgCrop = img[y1:y2, x1:x2]
        cv2.imshow("imgCrop", imgCrop)

        imgWhite = np.ones((imgsize,imgsize,3),np.uint8)*255
        imgCropshape = imgCrop.shape

        aspect = h/w

        if aspect > 1 :
            k = imgsize/h
            wcal = math.ceil(k* w)
            imgre = cv2.resize(imgCrop,(wcal,imgsize))
            imgreshape = imgre.shape
            wgap = math.ceil((imgsize-wcal)/2)
            imgWhite[:,wgap:wcal+wgap] = imgre #ทำให้อยู่ตรงกลาง
        else:
            k = imgsize/w
            hcal = math.ceil(k* h)
            imgre = cv2.resize(imgCrop,(imgsize,hcal))
            imgreshape = imgre.shape
            hgap = math.ceil((imgsize-hcal)/2)
            imgWhite[hgap:hcal+hgap,:] = imgre #ทำให้อยู่ตรงกลาง
        cv2.imshow("imgwhite", imgWhite)
    cv2.imshow("Image", img)
    cv2.waitKey(1)
