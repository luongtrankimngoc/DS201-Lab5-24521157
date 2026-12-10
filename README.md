# DS201 - Lab 5: Transformer Encoder

**Sinh viên:** Lương Trần Kim Ngọc  
**MSSV:** 24521157  
**Học phần:** DS201 - Deep Learning trong Khoa học Dữ liệu

## Nội dung

- **Bài 1:** Phân loại 4 domain (`app`, `cosmetic`, `fashion`, `mobile`) trên UIT-ViOCD.
- **Bài 2:** Nhận diện thực thể trên PhoNER_COVID19 bản syllable, với 21 nhãn BIO thuộc 10 loại thực thể.
- **Bài 3\*:** Huấn luyện lại mô hình phân loại khi bỏ positional encoding (PE), rồi so sánh với mô hình có PE.

Notebook được phát triển từ `Lab5-ThucHanh.ipynb` của học phần: hoàn thiện 6 TODO, tổ chức pipeline dùng chung, bổ sung kiểm tra mô hình và phân tích kết quả.

## Tệp nộp bài

| Tệp | Nội dung |
| --- | --- |
| [24521157_Lab05.ipynb](24521157_Lab05.ipynb) | Notebook có code, Markdown, output huấn luyện, biểu đồ, đánh giá test và bảng C.3 |
| [24521157_Lab05_BaoCao.pdf](24521157_Lab05_BaoCao.pdf) | Báo cáo phương pháp, kết quả và nhận xét |
| [.gitignore](.gitignore) | Loại trừ dữ liệu gốc, checkpoint, tệp tạm và thông tin xác thực |

## Chạy trên Kaggle

1. Tải notebook `.ipynb` trong repository và import vào một Kaggle Notebook.
2. Chọn **GPU** trong Settings/Session options và bật **Internet** để tải dữ liệu công khai, cài `seqeval` nếu thiếu.
3. Giữ `SMOKE_TEST=False` để dùng toàn bộ dữ liệu; `RUN_ABLATION=True` để chạy thêm Bài 3\*.
4. Chạy các cell từ trên xuống. Kiểm tra cell môi trường in `device: cuda`.
5. Sau khi chạy, lưu phiên bản có output. Dùng kết quả từ cùng một lần chạy cho notebook và báo cáo.

Notebook sử dụng PyTorch, NumPy, pandas, Matplotlib, scikit-learn và seqeval. Môi trường của lần chạy được báo cáo là **Python 3.13.16, PyTorch 2.11.0+cu130 trên CUDA**. Kaggle có thể thay đổi môi trường; kết quả không được đảm bảo giống tuyệt đối trên GPU hoặc phiên bản khác.

**Không cần Kaggle API key**, `kaggle.json` hoặc token Hugging Face. Không đưa khóa hay thông tin đăng nhập vào code/output. Các URL tải dữ liệu và checksum SHA-256 nằm trong notebook. Nếu tải trực tiếp thất bại, có thể gắn private Dataset và chỉnh `INPUT_DATA` theo cấu trúc đường dẫn của notebook; vẫn giữ kiểm tra checksum.

## Dữ liệu và cấu hình

| Dữ liệu | Train | Dev | Test | Nhãn sử dụng |
| --- | ---: | ---: | ---: | --- |
| UIT-ViOCD | 4.387 | 548 | 549 | Domain, không dùng nhãn complaint |
| PhoNER_COVID19 syllable | 5.027 | 2.000 | 3.000 | Nhãn BIO, giữ nguyên căn chỉnh token/nhãn |

Chuẩn hóa Unicode NFC và chữ thường; từ điển riêng chỉ xây từ train. `PAD=0`, `UNK=1`; nhãn đệm NER là `-100` và nhãn `O` vẫn được tính loss. Review giới hạn 128 token; câu NER không bị cắt.

Hai mô hình riêng sử dụng encoder **3 lớp post-norm**, `d_model=256`, 8 head, `FFN=1024`, dropout 0.1 và PE hình sin. Phân loại dùng masked mean pooling; NER dự đoán nhãn từng token. Embedding được học từ đầu, không dùng pretrained hoặc CRF.

Huấn luyện bằng AdamW: learning rate `3e-4`, weight decay `0.01`, batch size 32, tối đa 15 epoch, gradient clipping 1, seed 42. Chọn checkpoint bằng F1 dev; khi hòa F1 ưu tiên dev loss thấp hơn. Early stopping sau 3 epoch không tăng F1 dev. Tập test chỉ dùng đánh giá sau khi chốt mô hình.

## Kết quả

| Bài | Độ đo chính | F1 dev | F1 test | Số tham số | Giây/epoch |
| --- | --- | ---: | ---: | ---: | ---: |
| Phân loại domain có PE | macro-F1 | 0.8530 | 0.8736 | 3.076.612 | 3.1376 |
| NER có PE | F1 thực thể | 0.6668 | 0.6559 | 2.985.493 | 3.2227 |

- **Phân loại:** accuracy test **0.9107**. F1 cao nhất ở `app` (**0.9695**) và thấp nhất ở `mobile` (**0.7216**).
- **NER:** precision **0.6701**, recall **0.6424**, micro-F1 thực thể **0.6559**, chấm theo strict IOB2. Token accuracy **0.8941** chỉ là độ đo phụ.
- **Bỏ PE:** macro-F1 dev/test đạt **0.8628 / 0.8768**; cao hơn có PE lần lượt **0.98 / 0.32 điểm phần trăm**. Chỉ một seed và chênh lệch nhỏ chưa đủ để kết luận bỏ PE luôn tốt hơn.

Giây/epoch chỉ đo phần huấn luyện, không gồm dev/test. Macro-F1 domain và F1 thực thể thuộc hai nhiệm vụ khác nhau, không so sánh trực tiếp độ lớn giữa chúng. Chi tiết từng nhãn, confusion matrix và đường học được trình bày trong notebook và PDF.

## Tham khảo

- Đề Lab 5.docx và notebook Lab5-ThucHanh.ipynb của học phần DS201.
- Vaswani et al. (2017), [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf).
- [UIT-ViOCD](https://huggingface.co/datasets/tarudesu/ViOCD).
- [PhoNER_COVID19](https://github.com/VinAIResearch/PhoNER_COVID19).
- [PyTorch MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) và [seqeval](https://github.com/chakki-works/seqeval).

Dữ liệu gốc và checkpoint không được đưa vào repository. Việc sử dụng lại dữ liệu cần tuân theo điều kiện của nguồn phát hành.
