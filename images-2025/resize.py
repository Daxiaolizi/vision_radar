'''
Author: Daxiaolizi
Date: 2026-01-28 10:40:11
'''
import cv2

# 指定要导入的图片路径
input_path = '125match.jpg'  # 替换为你的图片文件名
output_path = '125resizedmatch.jpg'  # 输出文件名

# 读取图片
image = cv2.imread(input_path)

# 检查图片是否读取成功
if image is None:
    print('图片读取失败，请检查路径和文件名。')
else:
    # 调整图片大小为1730x890
    resized_image = cv2.resize(image, (1730, 890))
    # 保存图片
    cv2.imwrite(output_path, resized_image)
    print('图片已保存为', output_path)