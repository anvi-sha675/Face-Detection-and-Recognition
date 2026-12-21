import cv2

def show_image(img, title="Output"):
    cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()