import cv2 as cv
import numpy as np
#255
def show_img(mask):
    cv.imshow('mask',mask)
    cv.waitKey(0)
    cv.destroyAllWindows()
def main():
    mask=np.ones((512,512,3),np.uint8)*255
    mask=cv.rectangle(mask,(128,128),(512,512),(0,0,0),-1)
    show_img(mask)


if __name__ == '__main__':
    main()