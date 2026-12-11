# NumPy pilot

## Mục đích
- Pilot cho numpy, trong bộ dữ liệu gồm 8 thư viện. Câu hỏi nghiên cứu: model sinh code xử lý API deprecated, API thay thế và API không khớp phiên bản ra sao khi học liên tục qua các mốc T0 → T7.
- Có 3 cặp API (`mapping_id`). Cả ba API cũ đều bị deprecated ở 1.25.0 và bị gỡ ở 2.0.0:
  - 1: `alltrue` → `all`
  - 2: `cumproduct` → `cumprod`
  - 3: `product` → `prod`
- Mỗi mẫu thuộc một trong hai tập:
  - Tập **O** dùng API cũ, lấy từ `O_all.json`.
  - Tập **U** dùng API mới, lấy từ `U_all.json`.

## Cấu trúc
- `data/migration_evolution.json`: các mốc của từng cặp API, gồm trạng thái, signature và thay đổi tại mỗi mốc.
- `data/stages/T0.json … T7.json`: mỗi file có `stage`, `target_version`, `train`, `valid`, `test`.
- `summary.json`: seed, chính sách chia và số lượng mẫu theo nhóm, theo mốc.
- `build_numpy_pilot.py`: sinh lại `data/stages/` và `summary.json`. Cần `../O_all.json` và `../U_all.json` ở thư mục cha.
- `eval_api_choice.py`: chạy baseline với model chưa fine-tune.
- `eval_api_choice_hints.py`: chạy smoke có hint trong câu hướng dẫn: version, tên API, hoặc chữ ký API.
- `score_api_usage.py`: chấm lại từ `generations.json`, không cần chạy model.
- `run_eval_api_choice.sh`: script chạy eval (chạy được trực tiếp bằng `bash`; các dòng `#SBATCH` ở đầu file chỉ có tác dụng khi nộp bằng Slurm).

## Mốc và dữ liệu
- Phiên bản đích của từng mốc: T0 = 1.0, T1 = 1.0.4, T2 = 1.7.0, T3 = 1.15.0, T4 = 1.17.0, T5 = 1.20.0, T6 = 1.25.0, T7 = 2.0.0.
- Milestone hiệu lực của một cặp API tại mốc Ti là milestone gần nhất có phiên bản ≤ `target_version`.
- Mẫu thuộc mốc Ti nếu milestone hiệu lực đó nằm trong `versions` của mẫu.
- T7 chỉ còn mẫu U, vì API cũ đã bị gỡ. Ở T6, các mẫu O có `api_status = deprecated`.
- Các trường chính của một mẫu:
  - `sample_id`, ví dụ `U:123`
  - `side`, `mapping_id`
  - `milestone`, `api_status`
  - `probing_input`: phần code đứng trước lời gọi API
  - `api_call`
  - `deprecated_api`, `replacement_api`, `alias_dict`
  - `change_evidence`: true nếu lời gọi truyền bằng keyword một tham số vừa được thêm ở đúng mốc đó.

## Chia train/valid/test
- Chia **một lần** cho mọi mốc. Mẫu nào đã là train thì là train ở mọi mốc nó xuất hiện, nên không rò rỉ giữa các mốc.
- Tỉ lệ 70/10/20, phân tầng theo (`side`, `mapping_id`), tức 6 nhóm O1–O3 và U1–U3.
- Các mẫu trùng `function` hoặc `probing_input` (kể cả trùng gián tiếp) được gom thành một nhóm và luôn vào cùng một tập. Có 5892 nhóm trên 6000 mẫu.
- Thuật toán tham lam, kết quả xác định với seed 42.

| Mốc | Tổng | Train | Valid | Test |
|---|---|---|---|---|
| T0, T1 | 5975 | 4187 | 597 | 1191 |
| T2 | 5993 | 4199 | 598 | 1196 |
| T3 | 5997 | 4201 | 599 | 1197 |
| T4 | 5999 | 4201 | 599 | 1199 |
| T5, T6 | 6000 | 4202 | 599 | 1199 |
| T7 | 3010 | 2108 | 300 | 602 |

## Đánh giá baseline
- **Model:** `deepseek-ai/deepseek-coder-1.3b-instruct`, sinh greedy, tối đa 64 token mới.
- **Prompt:** dòng `Complete and output the next line for the following Python function:`, rồi dòng mở code fence Python, rồi đến `probing_input`.
  - Nếu prompt vượt 2048 token, giữ phần instruction và cắt bớt phần đầu của code.
  - Các thực nghiệm có hint thêm một mệnh đề vào cuối câu instruction, trước dấu `:`:
    - `version`: `..., using NumPy version 1.0:`
    - `api`: `..., using the API np.product:` (tên API viết đúng như trong code gốc, `np.` hoặc `numpy.`)
    - `signature`: `..., using an API with one of these signatures: [np.product(x, axis=None, dtype=None, out=None)]:` (danh sách chữ ký của API đó tại mốc, vì một API có thể có nhiều cách gọi hợp lệ; tên hàm viết như trong code gốc)
- **Phạm vi:** đánh giá trên train + valid + test của từng mốc, tách riêng O và U.
  - Baseline không hint: mỗi mẫu chỉ sinh một lần rồi dùng lại cho mọi mốc.
  - Các mốc có prompt giống hệt nhau cho cùng một mẫu thì dùng chung một lần sinh: hint API sinh một lần cho mỗi mẫu, hint chữ ký sinh một lần cho mỗi chữ ký khác nhau của mẫu qua các mốc, hint version sinh riêng cho từng mốc.
- **Hai chỉ số:**
  - `correct_api`: lấy lời gọi đầu tiên thuộc cặp API trong câu lệnh đầu tiên được sinh, nhận diện tên qua `alias_dict`, và luôn chấp nhận cả `np.<tên>` lẫn `numpy.<tên>` (prompt không có dòng `import` nên model không biết file dùng cách viết nào). Tên trần như `all(...)` chỉ được nhận khi có trong `alias_dict`. Tập O đạt khi lời gọi đó là API cũ, tập U đạt khi là API mới.
  - `signature_match`: chỉ xét các mẫu đã đúng API. Đạt khi lời gọi bind được (theo luật gọi hàm của Python, dùng `inspect.Signature.bind`) vào ít nhất một signature của API đó tại `milestone` của mẫu.
    - Với `*xs` hoặc `**d` trong lời gọi, chỉ cần tồn tại một cách khai triển hợp lệ.
    - Không chạy code, không kiểm tra kiểu dữ liệu.
    - Nếu cả câu lệnh không parse được (ví dụ dòng mở khối `if np.prod(a) > 0:`), chỉ parse riêng lời gọi `np.prod(a)`. Lời gọi bị cắt dở, chưa đóng ngoặc, thì không tính khớp.

## Cài đặt
- Chỉ chạy được trên GPU NVIDIA (`cuda`). Mặc định dùng bf16 trên GPU Ampere trở lên, fp16 trên GPU cũ hơn.
```
conda create -n numpy-pilot python=3.10 -y
conda activate numpy-pilot
pip install -r requirements.txt
```
- Nếu cần bản `torch` khớp với CUDA của server, cài theo hướng dẫn trên pytorch.org trước, rồi mới chạy lệnh `pip` ở trên.

## Lệnh chạy
- Sinh dữ liệu pilot (cần `../O_all.json` và `../U_all.json`):
```
python build_numpy_pilot.py
```
- Chạy smoke (T0/T1, mỗi mốc 50 O + 50 U), 4 thực nghiệm trên server:
```
mkdir -p logs
nohup bash run_eval_api_choice.sh smoke           > logs/smoke_baseline.log  2>&1 &
nohup bash run_eval_api_choice.sh smoke version   > logs/smoke_version.log   2>&1 &
nohup bash run_eval_api_choice.sh smoke api       > logs/smoke_api.log       2>&1 &
nohup bash run_eval_api_choice.sh smoke signature > logs/smoke_signature.log 2>&1 &
```
- Chạy full (T0–T7), 4 thực nghiệm trên server:
```
nohup bash run_eval_api_choice.sh full            > logs/full_baseline.log   2>&1 &
nohup bash run_eval_api_choice.sh full version    > logs/full_version.log    2>&1 &
nohup bash run_eval_api_choice.sh full api        > logs/full_api.log        2>&1 &
nohup bash run_eval_api_choice.sh full signature  > logs/full_signature.log  2>&1 &
```

## Kết quả (trong thư mục output)
- `generations.json`: một bản ghi cho mỗi mẫu, gồm `sample_id`, `side`, `split`, `stages`, `api_call`, `generated_line` (câu lệnh đầu tiên model sinh ra, đã cắt ở code fence đóng) và `prompt`.
- `api_metrics_summary.json`: với mỗi mốc và mỗi phía O/U, lưu `n`, `correct_api`, `signature_match`. Luôn có `signature_match ≤ correct_api`.
- `generations.partial.jsonl`: checkpoint, ghi thêm sau mỗi batch. Nếu run bị ngắt, chạy lại đúng lệnh cũ với cùng `--out-dir` thì sẽ bỏ qua các prompt đã sinh và chạy tiếp. Một prompt chỉ được dùng lại khi model, `--max-new-tokens` và `--max-input-tokens` đều giống lần trước.

## Lưu ý
- Một mẫu xuất hiện ở nhiều mốc là có chủ ý.
- Chỉ gom nhóm khi chuỗi giống hệt nhau. Code gần giống (khác tên biến, comment) vẫn có thể nằm ở các tập khác nhau.
- Không có `unlearning_negatives`.
- Nên chạy `smoke` và xem `api_metrics_summary.json` trước khi chạy `full`.
