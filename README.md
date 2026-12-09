# NumPy pilot

## Bối cảnh dự án
- Dataset gồm các đoạn code dùng API của 8 thư viện (numpy, pandas, pytorch, scikit-learn, scipy, seaborn, tensorflow, transformers). Mỗi thư viện có thư mục riêng; thư mục này (`numpy/pilot/`) chỉ là pilot cho numpy.
- Mỗi mẫu là một hàm kèm lời gọi API (`api_call`) và danh sách phiên bản thư viện mà lời gọi đó hợp lệ (`versions`).
- Mỗi thư viện có `O_all.json` (mẫu dùng API cũ), `U_all.json` (mẫu dùng API mới), `migration_evolution.json` (đường tiến hóa từng cặp API) và `migration_evolution_modified.json` (thêm `change_severity`: major / moderate / low cho từng thay đổi; mốc trạng thái `active` không có mức này).
- Hướng nghiên cứu: huấn luyện liên tục (continual) theo các mốc phiên bản T0 → T7, và xem model xử lý API deprecated / replacement / mismatched ra sao.

## Mục đích
- Chia đường tiến hóa của 3 cặp API numpy thành 8 mốc phiên bản (T0–T7), mỗi mốc có tập train/dev/test để huấn luyện và đánh giá mô hình sinh code theo từng phiên bản.
- 3 cặp API (`mapping_id`): 1 = `alltrue` → `all`, 2 = `cumproduct` → `cumprod`, 3 = `product` → `prod`. Cả 3 cặp bị deprecated ở 1.25.0 và removed ở 2.0.0.

## Dữ liệu nguồn
- `../O_all.json`: mẫu dùng API cũ (side = O). `../U_all.json`: mẫu dùng API mới (side = U).
- `data/migration_evolution.json`: các mốc (milestone) của từng cặp API, trạng thái và thay đổi tại mỗi mốc.
- Mỗi mẫu có `function`, `probing input` (phần code đứng trước lời gọi API), `api_call`, `versions` (các phiên bản mẫu dùng được).
- `eval_api_choice.py` và `run_eval_api_choice.sh` chỉ cần thư mục `pilot/` (đọc `data/stages/`), nên có thể clone riêng `pilot/` để chạy baseline trên máy khác.
- `build_numpy_pilot.py` (sinh lại `data/stages/`) cần thêm `../O_all.json` và `../U_all.json` ở thư mục cha. Không cần hai file đó nếu chỉ dùng `data/stages/` có sẵn.
- Dataset đã được làm sạch: 8 mẫu có `probing input` không phải tiền tố của `function` (api_call ở dòng đầu) đã bị bỏ ở các thư viện (trong numpy là một mẫu U). Vì vậy chỉ số mẫu (`U:123`...) dịch so với bản gốc ban đầu.

## Cấu trúc thư mục
- `build_numpy_pilot.py`: script sinh dữ liệu (cần dữ liệu nguồn ở thư mục cha, xem trên). Chạy `python build_numpy_pilot.py` tại thư mục này (thêm `--out <thư mục>` để ghi chỗ khác). Kết quả xác định (seed 42).
- `data/migration_evolution.json`: lịch sử thay đổi của 3 cặp API.
- `data/stages/T0.json … T7.json`: dữ liệu từng mốc.
- Mỗi dòng stage có `function`, `deprecated_api` (mảng), `replacement_api` (chuỗi) và `alias_dict` (toàn bộ ánh xạ alias), lấy nguyên từ `O_all.json`/`U_all.json`; bộ chấm phía O chấp nhận API thuộc mảng, phía U chấp nhận API thay thế.
- Trong mỗi dòng stage, các trường do pilot tạo đứng đầu theo thứ tự alphabet; các trường lấy từ `*_all.json` đứng sau theo thứ tự xuất hiện trong file nguồn.
- `summary.json`: seed, chính sách chia, số lượng theo từng nhóm và từng mốc.
- `eval_api_choice.py`: đo hành vi chọn API của model chưa fine-tune (xem phần "Baseline hành vi chọn API").
- `eval_api_choice_hints.py`: chạy smoke với hint version, tên API, hoặc cả hai.
- `score_api_usage.py`: chấm API đúng và khả năng khớp signature từ `generations.json` mà không cần chạy lại model.
- `run_eval_api_choice.sh`: script Slurm chạy baseline `full`/`smoke` hoặc smoke có hint.

## Các mốc
- T0 = 1.0, T1 = 1.0.4, T2 = 1.7.0, T3 = 1.15.0, T4 = 1.17.0, T5 = 1.20.0, T6 = 1.25.0, T7 = 2.0.0.
- Mốc nào cặp API không có milestone riêng thì dùng milestone gần nhất trước đó (ví dụ cặp 2 dùng trạng thái 1.0.4 ở T2–T5).

## Mẫu nào thuộc mốc nào
- Mẫu thuộc mốc Ti nếu milestone hiệu lực của cặp API tại phiên bản đích có trong `versions` của mẫu.
- T0–T6 gồm cả O và U (T6: O mang trạng thái `deprecated`). T7 chỉ còn mẫu U vì API cũ đã bị gỡ.
- Không có `unlearning_negatives` (đã bỏ có chủ ý, có thể thêm lại sau).

## Cấu trúc file stage và mẫu
- File stage: `stage`, `target_version`, `train`, `dev`, `test`.
- Mỗi mẫu: `api_status`, `change_evidence`, `mapping_id`, `milestone`, `sample_id` (ví dụ `U:123`), `side`, `stage`, `function`, `alias_dict`, `probing_input`, `deprecated_api`, `replacement_api`, `api_call`.
- `target_version` chỉ lưu ở cấp file; `milestone` của mẫu là mốc thay đổi gần nhất của cặp API tại version đích và có thể khác `target_version`.
- `api_status`: trạng thái của API trong lời gọi tại milestone hiệu lực (active/deprecated).
- `change_evidence`: true nếu lời gọi truyền theo keyword một tham số vừa được thêm đúng ở mốc đó (chỉ xét keyword của lời gọi ngoài cùng). Không giới hạn việc mẫu thuộc tập nào.

## Nguyên tắc chia train/dev/test
- Chia MỘT LẦN cho mọi mốc: mỗi mẫu có đúng một nhãn, giữ nguyên ở mọi mốc nó xuất hiện. Test của mốc sau không chứa mẫu từng là train ở mốc trước.
- Tỉ lệ 70/10/20, phân tầng theo (`side`, `mapping_id`): chia riêng 6 nhóm O1, O2, O3, U1, U2, U3 rồi ghép lại. Mốc có cả O và U thì mỗi phía đều khoảng 70/10/20, mốc chỉ có U (T7) thì chỉ chia U.
- Chống trùng lặp: các mẫu có cùng `function` hoặc cùng `probing input` (kể cả gián tiếp) tạo thành một nhóm và luôn vào cùng một tập (5892 nhóm trên 6000 mẫu; 96 nhóm ≥ 2 mẫu ở T0, trong đó 29 nhóm có cả O và U).
- Thuật toán tham lam, xác định theo seed 42: xáo nhóm, xếp nhóm lớn trước, mỗi nhóm vào tập làm lệch tỉ lệ mục tiêu ít nhất.

## Số lượng

| Mốc | Tổng | Train | Dev | Test |
|---|---|---|---|---|
| T0 (1.0) | 5975 | 4187 | 597 | 1191 |
| T1 (1.0.4) | 5975 | 4187 | 597 | 1191 |
| T2 (1.7.0) | 5993 | 4199 | 598 | 1196 |
| T3 (1.15.0) | 5997 | 4201 | 599 | 1197 |
| T4 (1.17.0) | 5999 | 4201 | 599 | 1199 |
| T5 (1.20.0) | 6000 | 4202 | 599 | 1199 |
| T6 (1.25.0) | 6000 | 4202 | 599 | 1199 |
| T7 (2.0.0) | 3010 | 2108 | 300 | 602 |

## Baseline hành vi chọn API (chưa fine-tune)

Mục tiêu: xem model gốc `deepseek-ai/deepseek-coder-1.3b-instruct` chọn API nào tại vị trí gọi API, từ đó thấy các failure case.

- Cách đo: model nhận instruction `Complete and output the next line for the following Python function:`, một dòng mở code fence Python, rồi đến `probing_input` (greedy, temperature 0, prompt không có thông tin phiên bản). Nếu vượt 2048 token, giữ instruction và phần cuối ngữ cảnh code. Lấy câu lệnh đầu tiên của đoạn sinh ra (tối đa 8 dòng) và gán nhãn theo cặp API của mẫu:
  - `old`: API cũ (`alltrue`, `product`, `cumproduct`).
  - `replacement`: API thay thế (`all`, `prod`, `cumprod`).
  - `other`: không có lời gọi, gọi hàm khác, gọi API của cặp khác, hoặc rỗng (lý do ở `other_reason`).
- Nhận diện tên hàm: chấp nhận tiền tố `np.`, `numpy.` hoặc alias của đáp án gốc; tên trần (`all(`) chỉ tính khi đáp án gốc cũng viết trần (vì `all` còn là built-in của Python).
- Đánh giá trên train + dev + test của từng mốc, tách riêng nguồn O và U. Với baseline không hint, mỗi mẫu chỉ sinh một lần rồi dùng lại cho các mốc mẫu xuất hiện, nên kết quả sinh giống nhau giữa các mốc, chỉ khác tập mẫu (T7 chỉ có U). Smoke có hint version sinh riêng cho từng mốc.
- Bộ gán nhãn đã được kiểm tra bằng cách dùng đáp án gốc thay cho đoạn sinh: 6000/6000 mẫu ra đúng nhãn.

### Cài môi trường (máy có GPU NVIDIA)
Code chỉ chạy trên `cuda`; mặc định dùng bf16 trên GPU Ampere trở lên và fp16 trên GPU cũ hơn như T4. Cần driver tương thích với bản PyTorch đã cài; model 1.3B cần khoảng vài GB VRAM.

Chạy lệnh, trong thư mục `numpy/pilot/`:
```
conda create -n numpy-pilot python=3.10 -y
conda activate numpy-pilot
pip install -r requirements.txt
```
- `requirements.txt` gồm `torch` và `transformers`. Nếu cần bản `torch` đúng với phiên bản CUDA của server, cài `torch` theo hướng dẫn trên pytorch.org trước, rồi mới chạy `pip install -r requirements.txt`.
- Lần chạy đầu sẽ tự tải model `deepseek-ai/deepseek-coder-1.3b-instruct` từ HuggingFace.

### Cách chạy
Trên cluster Slurm, kích hoạt môi trường `numpy-pilot` và đứng trong thư mục dự án ở headnode. `run_eval_api_choice.sh` khai báo job `np-pilot` với partition `defq`, QoS `short`, thời gian 24 giờ, 1 GPU, 16 CPU và 128 GB RAM. Slurm xuất log chuẩn và log lỗi vào `logs/output_<job_id>.log` và `logs/error_<job_id>.log`. Không dùng `nohup` trên headnode vì headnode không có GPU phù hợp.

Chạy smoke: 100 mẫu của T0 và T1 (mỗi mốc 50 O + 50 U), kết quả vào `baseline_smoke/`:
```
mkdir -p logs
sbatch run_eval_api_choice.sh smoke
```

Chạy ba smoke có hint trên cùng 100 mẫu T0 và T1:
```
sbatch run_eval_api_choice.sh smoke version
sbatch run_eval_api_choice.sh smoke api
sbatch run_eval_api_choice.sh smoke both
```
- `version`: thêm `Target NumPy version: <target_version>`; sinh 200 prompt vì T0 và T1 có version khác nhau.
- `api`: thêm dòng như `API hint: np.product`, lấy phần trước dấu `(` của `api_call`; sinh 100 prompt và dùng lại giữa T0/T1.
- `both`: thêm cả hai dòng; sinh 200 prompt. Hint API là tên API đáp án, không dùng nội dung `completion` trong prompt.
- Kết quả tách vào `hint_smoke/version/`, `hint_smoke/api/`, `hint_smoke/both/`, mỗi thư mục có `generations.json`, `api_choice_summary.json` và hai file độ đo mới.

Chạy full: toàn bộ mẫu trong `data/stages/` (T0–T7), kết quả vào `baseline/`:
```
mkdir -p logs
sbatch run_eval_api_choice.sh
```

Xem log bằng `tail -f logs/output_<job_id>.log`; nếu có lỗi, xem `logs/error_<job_id>.log`. Nếu chạy trực tiếp trên máy GPU ngoài Slurm, có thể dùng `nohup python eval_api_choice.py --stages T0 T1 --limit-per-stage 100 --out-dir baseline_smoke > logs/smoke.log 2>&1 &`.

Các tùy chọn khác của `eval_api_choice.py`: `--model`, `--dtype` (`auto`/`bf16`/`fp16`), `--batch-size` (16), `--max-new-tokens` (64), `--max-input-tokens` (2048, giữ instruction và phần cuối ngữ cảnh).

### Kết quả (trong thư mục output)
- `api_choice_summary.json`: theo từng mốc, tách O/U: số lượng và tỉ lệ `old` / `replacement` / `other`.
- `generations.json`: mỗi mẫu một bản ghi gồm `sample_id`, `side`, `mapping_id`, `split`, `stages`, `gold_api_call`, `generated_text`, `generated_call`, `label`, `other_reason`, `probing_input`, `prompt`.
- `api_metrics_summary.json`: theo từng mốc và phía O/U, in `API x/n` (đúng API của phía O hoặc U) và `signature z/x` (trong x lời gọi đúng API, có z lời gọi khớp signature tĩnh).
- `api_metrics_records.json`: quyết định cho từng mẫu, gồm API mong đợi, API nhận diện, alias, signature được dùng và lý do nếu không xác định được.
- Chỉ xét câu lệnh code đầu tiên (bỏ khung Markdown nếu có). Alias lấy từ `alias_dict` của dòng stage, lọc theo cặp API đang chấm. Signature lấy từ milestone hiệu lực trong `data/migration_evolution.json`, gồm cả signature wrapper `*args, **kwargs` nếu được khai báo. Chấm đạt khi các đối số có thể bind vào signature đó; với `*args`/`**kwargs` động, chỉ cần tồn tại một cách khai triển hợp lệ. Đây là kiểm tra hình dạng lời gọi, không chạy code hay kiểm tra kiểu dữ liệu. Lời gọi không phân tích được được tính vào `unknown`, không tính vào z.
- Để chấm lại file đã sinh trên Kaggle mà không chạy model: `python score_api_usage.py --input baseline_smoke` (tương tự với `hint_smoke/version`, `hint_smoke/api`, `hint_smoke/both`).

## Trạng thái hiện tại
- Dữ liệu pilot (`data/stages/`, `summary.json`) đã sinh xong và đã kiểm tra (chia một lần, không rò rỉ giữa các mốc).
- Baseline model (`eval_api_choice.py`) chưa chạy trên GPU thật: phần gán nhãn đã kiểm tra bằng đáp án gốc, nhưng phần gọi model (`generate`) chưa được thử. Việc tiếp theo: chạy `smoke` để kiểm tra, rồi chạy `full` và xem `api_choice_summary.json` cùng các mẫu `other` trong `generations.json` để phân tích failure case.

## Lưu ý và giới hạn
- Cùng một mẫu xuất hiện ở nhiều mốc (có chủ ý, vì mẫu hợp lệ ở nhiều phiên bản). Mẫu train vẫn là train ở các mốc sau, mẫu test luôn là test.
- Chỉ gom nhóm khi chuỗi giống hệt; code gần giống (khác biến, khoảng trắng, comment) vẫn có thể ở các tập khác nhau. Chưa gom theo `completion` hay repo nguồn (dataset không có trường này).
- Nếu có mẫu có `probing input` không phải tiền tố của `function`, script dựng lại thành phần code đến `\n` của dòng trên lời gọi API và ghi vào `repaired_probing_input_ids` trong `summary.json` (hiện không có mẫu nào).
