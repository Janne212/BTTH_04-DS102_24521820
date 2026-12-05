# BTTH_04-DS102_24521820
Thực hiện nội dung assignment 3 và 4 trong yêu cầu bài thực hành 04

# Thông tin người thực hiện
Họ và Tên: Phan Thị Thùy Trang

MSSV: 24521820

Gmail: 24521820@gm.uit.edu.vn

# Nội dung bài thực hành
## 1. Thực hiện chạy trên mô hình SVM tự cài đặt
Cài đặt dựa trên preliminaries.ipynb và hướng dẫn thực hành.

Đánh giá: 
- Chưa lưu được giá trị loss theo epoch để vẽ biểu đồ so sánh tăng giảm loss theo epoch
- Kết quả độ đo chỉ ra có dấu hiệu bias cho một nhãn

## 2. Thực hiện chạy trên mô hình SVM trong thư viện học máy
Sử dụng SVM trong thư viện Sklearn với cách đọc dữ liệu như SVM tự cài đặt sử dụng. 

Đánh giá: 
- Chưa lưu được giá trị loss theo epoch để vẽ biểu đồ so sánh tăng giảm loss theo epoch
- Chưa lưu kết quả thành file riêng mà thực hiện tự nhập kết quả hiện ra từ terminal thủ công vào file README.md

## 3. So sánh kết quả
| Metric | SVM tự cài đặt | SVM (Sklearn) |
|---|---|---|
| Precision | 0.5436 | 0.6832 |
| Recall | 1.0000 | 0.6790 |
| F1-score | 0.7043 | 0.6811 |
