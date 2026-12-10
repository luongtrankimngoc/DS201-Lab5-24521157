# DS201 - Lab 5: Transformer Encoder

**Sinh viên:** Lương Trần Kim Ngọc  
**MSSV:** 24521157  
**Học phần:** DS201 - Deep Learning trong Khoa học Dữ liệu

## Tệp nộp bài

| Tệp | Nội dung |
| --- | --- |
| [24521157_Lab05.ipynb](24521157_Lab05.ipynb) | Notebook có code, Markdown, output huấn luyện, biểu đồ, kết quả test và bảng tổng hợp C.3 |
| [24521157_Lab05_BaoCao.pdf](24521157_Lab05_BaoCao.pdf) | Báo cáo phương pháp, kết quả và nhận xét |
| [.gitignore](.gitignore) | Loại trừ dữ liệu gốc, checkpoint, bộ nhớ đệm và thông tin xác thực |

Hai tệp trên là bản nộp hiện tại. Notebook mẫu và báo cáo cũ không được giữ thành các tệp nộp riêng trên nhánh `main`.

## Nội dung thực hiện

- **Bài 1:** Phân loại 4 domain trên UIT-ViOCD: `app`, `cosmetic`, `fashion`, `mobile`.
- **Bài 2:** Nhận diện 10 loại thực thể với 21 nhãn BIO trên PhoNER_COVID19 bản syllable.
- **Bài 3\*:** Huấn luyện lại mô hình phân loại không có positional encoding (PE), so sánh với mô hình có PE.

Notebook phát triển từ `Lab5-ThucHanh.ipynb` của học phần, hoàn thiện 6 TODO. Phần 1–5 chuẩn bị dữ liệu và xây dựng mô hình; phần 6 huấn luyện; phần 7 trình bày đường học và kiểm tra B.6; phần 8 đánh giá test; phần 9 tổng hợp kết quả C.3; phần 10 là tài liệu tham khảo. Bản nộp không chứa các cell tự động viết báo cáo và xuất PDF của bản phát triển trước.

## Chạy lại trên Kaggle

1. Tải notebook `.ipynb` và import vào Kaggle Notebook.
2. Trong Settings/Session options, chọn **GPU** và bật **Internet**.
3. Để `SMOKE_TEST=False` nhằm dùng toàn bộ dữ liệu; `RUN_ABLATION=True` để chạy thêm Bài 3\*.
4. Chạy các cell từ trên xuống, kiểm tra môi trường in `device: cuda`.
5. Lưu phiên bản có output. Nếu chạy lại thí nghiệm, cập nhật báo cáo theo kết quả của lần chạy mới.

Để xem bài nộp hiện tại, chỉ cần mở notebook có output và PDF đi kèm. Thư viện sử dụng gồm PyTorch, NumPy, pandas, Matplotlib, scikit-learn và seqeval; notebook cài `seqeval` nếu thiếu. Lần chạy báo cáo dùng **Python 3.13.16, PyTorch 2.11.0+cu130 trên CUDA**. Sai khác môi trường hoặc GPU có thể làm số liệu thay đổi.

Notebook tải dữ liệu công khai theo URL và kiểm tra SHA-256. **Không cần Kaggle API key**, `kaggle.json` hoặc token Hugging Face. Nếu tải trực tiếp thất bại, có thể gắn private Dataset rồi đặt `INPUT_DATA` theo đúng cấu trúc đường dẫn của notebook; không bỏ kiểm tra checksum.

## Dữ liệu và cấu hình

| Dữ liệu | Train | Dev | Test | Nhãn sử dụng |
| --- | ---: | ---: | ---: | --- |
| UIT-ViOCD | 4.387 | 548 | 549 | Domain, không dùng nhãn complaint |
| PhoNER_COVID19 syllable | 5.027 | 2.000 | 3.000 | BIO, giữ nguyên căn chỉnh token/nhãn |

Chuẩn hóa NFC và chữ thường; từ điển riêng chỉ xây từ train. `PAD=0`, `UNK=1`; nhãn đệm NER là `-100`, còn nhãn `O` vẫn được tính loss. Review giới hạn 128 token, câu NER giữ nguyên độ dài.

Hai mô hình riêng có **3 encoder block post-norm**, `d_model=256`, 8 head, `FFN=1024`, dropout 0.1 và PE hình sin. Phân loại dùng masked mean pooling; NER dự đoán từng token. Embedding học từ đầu, không dùng pretrained hoặc CRF.

AdamW với learning rate `3e-4`, weight decay `0.01`, batch size 32, tối đa 15 epoch, gradient clipping 1 và seed 42. Chọn checkpoint theo F1 dev; khi hòa F1 ưu tiên dev loss thấp hơn. Early stopping sau 3 epoch không tăng F1 dev. Test dùng đánh giá sau khi chốt mô hình.

## Kết quả

| Bài | Độ đo | F1 dev | F1 test | Số tham số | Giây/epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| Phân loại domain có PE | macro-F1 | 0.8530 | 0.8736 | 3.076.612 | 3.1376 |
| NER có PE | F1 thực thể | 0.6668 | 0.6559 | 2.985.493 | 3.2227 |

- **Phân loại:** accuracy test **0.9107**; F1 cao nhất ở `app` (**0.9695**), thấp nhất ở `mobile` (**0.7216**).
- **NER:** precision **0.6701**, recall **0.6424**, micro-F1 thực thể **0.6559**, chấm theo strict IOB2. Token accuracy **0.8941** là độ đo phụ.
- **Không PE:** macro-F1 dev/test **0.8628 / 0.8768**, cao hơn có PE **0.98 / 0.32 điểm phần trăm**. Một seed và chênh lệch nhỏ chưa đủ để kết luận bỏ PE luôn tốt hơn.

Giây/epoch chỉ đo phần train, không gồm dev/test. Không so sánh trực tiếp độ lớn macro-F1 domain với F1 thực thể NER. Kết quả từng nhãn, confusion matrix và đường học nằm trong notebook và PDF.

## Tham khảo

- Đề Lab 5.docx và notebook Lab5-ThucHanh.ipynb của học phần DS201.
- Vaswani et al. (2017), [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf).
- [UIT-ViOCD](https://huggingface.co/datasets/tarudesu/ViOCD) và [PhoNER_COVID19](https://github.com/VinAIResearch/PhoNER_COVID19).
- [PyTorch MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) và [seqeval](https://github.com/chakki-works/seqeval).

Dữ liệu gốc, checkpoint và thông tin đăng nhập không được đưa vào repository. Sử dụng lại dữ liệu cần tuân theo điều kiện của nguồn phát hành.
