# Assist Canonicalizer cho Home Assistant

[![Release](https://img.shields.io/github/v/release/luuquangvu/assist-canonicalizer?style=flat&logo=github&label=Release&color=purple)](https://github.com/luuquangvu/assist-canonicalizer/releases)
[![HACS](https://img.shields.io/badge/HACS-Default-orange.svg?style=flat&logo=homeassistantcommunitystore&label=HACS)](https://github.com/hacs/integration)
[![Home Assistant](https://img.shields.io/badge/homeassistant-%3E%3D%202024.12.0-03a9f4?style=flat&logo=homeassistant&label=Home+Assistant)](https://www.home-assistant.io)

[![CI](https://img.shields.io/github/actions/workflow/status/luuquangvu/assist-canonicalizer/ci.yaml?style=flat&logo=github&label=CI)](https://github.com/luuquangvu/assist-canonicalizer/actions/workflows/ci.yaml)
[![Validation](https://img.shields.io/github/actions/workflow/status/luuquangvu/assist-canonicalizer/validation.yaml?style=flat&logo=github&label=Validation)](https://github.com/luuquangvu/assist-canonicalizer/actions/workflows/validation.yaml)
[![CodeQL](https://img.shields.io/github/actions/workflow/status/luuquangvu/assist-canonicalizer/github-code-scanning/codeql?style=flat&logo=github&label=CodeQL)](https://github.com/luuquangvu/assist-canonicalizer/actions/workflows/github-code-scanning/codeql)
[![Prettier](https://img.shields.io/github/actions/workflow/status/luuquangvu/assist-canonicalizer/prettier.yaml?style=flat&logo=prettier&label=Prettier)](https://github.com/luuquangvu/assist-canonicalizer/actions/workflows/prettier.yaml)

**[🇺🇸 English](README.md) | 🇻🇳 Tiếng Việt**

**Assist Canonicalizer** cải thiện khả năng nhận diện ý định (intent) của Home Assistant Assist bằng cách ánh xạ yêu cầu ngôn ngữ tự nhiên sang câu lệnh ý định chuẩn (canonical intent sentence) trước khi gửi tới nhân viên hội thoại mặc định. Bộ tích hợp hoạt động như một nhân viên hội thoại của Home Assistant và sử dụng cơ chế xếp hạng từ vựng đa tín hiệu (multi-signal lexical ranking) ngay trên hệ thống của bạn. Quy trình ánh xạ câu lệnh chuẩn (canonicalization) chạy cục bộ, không cần LLM hay dịch vụ bên ngoài.

Trong thực tế, cùng một yêu cầu có thể được diễn đạt theo nhiều cách. Thứ tự từ, từ đệm, bí danh hoặc lỗi chuyển giọng nói thành văn bản đều có thể ảnh hưởng đến kết quả. Assist Canonicalizer xử lý các biến thể này, còn Home Assistant vẫn đảm nhiệm bước nhận diện ý định và thực thi cuối cùng.

---

## Mục lục

- [Assist Canonicalizer cho Home Assistant](#assist-canonicalizer-cho-home-assistant)
  - [Mục lục](#mục-lục)
  - [Tính năng nổi bật](#tính-năng-nổi-bật)
  - [Cài đặt](#cài-đặt)
    - [Cách 1: Sử dụng Marketplace (Khuyến nghị)](#cách-1-sử-dụng-marketplace-khuyến-nghị)
    - [Cách 2: Sử dụng HACS (Phiên bản cũ)](#cách-2-sử-dụng-hacs-phiên-bản-cũ)
    - [Cách 3: Cài đặt thủ công](#cách-3-cài-đặt-thủ-công)
  - [Thiết lập và cấu hình](#thiết-lập-và-cấu-hình)
  - [Định tuyến ý định](#định-tuyến-ý-định)
  - [Cách hoạt động](#cách-hoạt-động)
  - [Kết quả đo kiểm](#kết-quả-đo-kiểm)
  - [Các hành động trong Công cụ](#các-hành-động-trong-công-cụ)
    - [Đặt nhân viên hội thoại dự phòng](#đặt-nhân-viên-hội-thoại-dự-phòng)
    - [Thử nghiệm so khớp](#thử-nghiệm-so-khớp)
    - [Xây dựng lại chỉ mục](#xây-dựng-lại-chỉ-mục)
    - [Xóa chỉ mục](#xóa-chỉ-mục)
    - [Chẩn đoán](#chẩn-đoán)
    - [Xuất danh sách ứng viên](#xuất-danh-sách-ứng-viên)
  - [Kiểm soát độ tin cậy và chuyển tiếp dự phòng](#kiểm-soát-độ-tin-cậy-và-chuyển-tiếp-dự-phòng)
  - [Khắc phục sự cố và gỡ lỗi](#khắc-phục-sự-cố-và-gỡ-lỗi)
    - [Các sự cố thường gặp](#các-sự-cố-thường-gặp)
    - [Quy trình chẩn đoán lỗi](#quy-trình-chẩn-đoán-lỗi)
  - [Yêu cầu hệ thống](#yêu-cầu-hệ-thống)
  - [Chất lượng mã nguồn và bảo mật](#chất-lượng-mã-nguồn-và-bảo-mật)
  - [Đóng góp](#đóng-góp)
  - [Giấy phép](#giấy-phép)
  - [Hỗ trợ dự án](#hỗ-trợ-dự-án)

---

## Tính năng nổi bật

- **Nhân viên hội thoại của Home Assistant**: Tích hợp trực tiếp vào Assist như một nhân viên hội thoại. Bộ tích hợp chuẩn hóa yêu cầu đầu vào rồi chuyển câu lệnh đã chọn qua luồng hội thoại tiêu chuẩn của Home Assistant.
- **Bộ xếp hạng từ vựng đa tín hiệu (Multi-Signal Lexical Ranking Engine)**: Chấm điểm ứng viên bằng bốn tín hiệu bổ trợ: **so khớp mờ RapidFuzz (RapidFuzz fuzzy matching)**, **độ tương đồng Jaccard cho n-gram ký tự (character n-gram Jaccard similarity)**, **truy xuất xác suất BM25 (BM25 probabilistic retrieval)** và **so khớp hành động theo ý định (intent action matching)**. Việc kết hợp các tín hiệu giúp kết quả xếp hạng ổn định hơn so với chỉ dựa vào một điểm số.
- **Tự động xây dựng chỉ mục ứng viên (Automatic Candidate Index Building)**: Tạo chỉ mục riêng cho từng ngôn ngữ từ các nguồn Home Assistant được hỗ trợ: ý định tích hợp sẵn, tệp YAML chứa mẫu câu tùy chỉnh, tên và bí danh thực thể, sổ đăng ký khu vực và tầng, cùng các giá trị tham số (slot) được mở rộng động.
- **Lưu ứng viên trên ổ đĩa (On-Disk Candidate Persistence)**: Lưu danh sách ứng viên chuẩn trong hệ thống lưu trữ của Home Assistant. Các lần xây dựng sau có thể dùng lại danh sách này thay vì phân tích lại toàn bộ mẫu câu và tệp YAML.
- **Bộ lọc độ tin cậy có thể cấu hình (Configurable Confidence Gates)**: Điều chỉnh việc chấp nhận kết quả qua hai ngưỡng **Độ tin cậy tối thiểu (Minimum Match Confidence)** và **Khoảng cách độ tin cậy cơ sở (Base Confidence Margin)**. Kết quả khớp từ vựng chính xác và các chính sách có bằng chứng mạnh khác có thể giảm khoảng cách yêu cầu. Nếu không có chính sách nới lỏng phù hợp, các hành động cạnh tranh, kể cả hành động đối nghịch đã biết, phải đạt mức chênh lệch đầy đủ theo cấu hình.
- **Bỏ qua bằng từ khóa nóng (Hot Word Bypass)**: Tùy chọn chỉ định từ khóa hoặc tiền tố đàm thoại (ví dụ `"Em gái"`). Khi gặp câu hỏi khó, yêu cầu phức tạp hoặc đàm thoại mở, tính năng này giúp ngăn hệ thống xếp hạng nhận diện sai lệch thành các lệnh nhà thông minh ngoài ý muốn, tự động cắt bỏ tiền tố từ khóa nóng và chuyển câu lệnh sạch tới nhân viên hội thoại dự phòng đã cấu hình (chẳng hạn như nhân viên hội thoại LLM).
- **Tiền kiểm nhận diện theo trạng thái thực tế và khôi phục có giới hạn (Live Recognition Preflight and Bounded Recovery)**: Xác minh câu lệnh chuẩn bằng bộ nhận diện ý định tích hợp sẵn của Home Assistant trước khi thực thi. Hệ thống thử tối đa ba ứng viên có độ tin cậy cao trước khi chuyển sang dự phòng, đồng thời cho phép một lần khôi phục nếu lệnh bị từ chối trước khi bộ xử lý ý định chạy.
- **Các hành động trong Công cụ**: Sáu hành động `set_fallback_agent`, `test_match`, `rebuild_index`, `clear_index`, `diagnostics` và `dump_candidates` cho phép thay đổi tuyến dự phòng, xem điểm xếp hạng, thông tin chỉ mục, dữ liệu chẩn đoán và quản lý vòng đời chỉ mục ngay trong bảng **Hành động** (Actions) của **Công cụ** (Tools) trong Home Assistant.
- **Chỉ mục riêng theo ngôn ngữ**: Quản lý độc lập chỉ mục cho từng ngôn ngữ và tự động đối chiếu biến thể ngôn ngữ với danh sách Home Assistant hỗ trợ.
- **Sử dụng tài nguyên có giới hạn (Bounded Resource Use)**: Giới hạn số ứng viên theo ý định và theo lượt xếp hạng, kết hợp tra cứu thưa tại thời điểm truy vấn trên dữ liệu sổ đăng ký (sparse query-time registry lookup). Cách này giúp kiểm soát mức sử dụng bộ nhớ trong khi vẫn đưa tên và bí danh thực thể động vào quá trình so khớp.
- **Chuẩn hóa cục bộ**: Các bước chuẩn hóa, lập chỉ mục, xếp hạng và kiểm tra khả năng khôi phục đều chạy trong Home Assistant. Bản thân bộ tích hợp không gửi dữ liệu đo từ xa hoặc yêu cầu tới dịch vụ đám mây; việc xử lý bên ngoài, nếu có, phụ thuộc vào nhân viên hội thoại dự phòng bạn chọn.

---

## Cài đặt

### Cách 1: Sử dụng Marketplace (Khuyến nghị)

> [!NOTE]
> Marketplace được tích hợp sẵn trong Home Assistant 2026.11.0 trở lên. Không cần cài đặt HACS riêng.

[![Mở Assist Canonicalizer trong Marketplace](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=luuquangvu&repository=assist-canonicalizer&category=integration)

1. Trong Home Assistant, vào **Cài đặt** (Settings) > **Marketplace**.
2. Tìm kiếm **Assist Canonicalizer** và chọn tiện ích.
3. Nhấp **Cài đặt (Install)** và xác nhận cài đặt.
4. Tiện ích được kích hoạt ngay; không cần khởi động lại Home Assistant trên phiên bản 2026.11.0 trở lên.

### Cách 2: Sử dụng HACS (Phiên bản cũ)

> [!NOTE]
> Chỉ sử dụng cách này nếu bạn vẫn đang dùng Home Assistant 2026.10.x trở về trước. Từ phiên bản 2026.11.0, HACS đã được thay thế bằng Marketplace tích hợp sẵn; trên các phiên bản này, liên kết bên dưới sẽ mở Marketplace.

[![Thêm Assist Canonicalizer vào HACS](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=luuquangvu&repository=assist-canonicalizer&category=integration)

1. Đảm bảo [HACS](https://hacs.xyz/) đã được cài đặt.
2. Mở **HACS** trong Home Assistant.
3. Tìm kiếm **Assist Canonicalizer** và nhấp **Tải xuống (Download)**.
4. Khởi động lại Home Assistant.

### Cách 3: Cài đặt thủ công

1. Tải bản phát hành mới nhất từ mục [Releases](https://github.com/luuquangvu/assist-canonicalizer/releases).
2. Giải nén tệp tin và sao chép thư mục `custom_components/assist_canonicalizer` vào thư mục `<config_dir>/custom_components/` của Home Assistant.
3. Khởi động lại Home Assistant.

---

## Thiết lập và cấu hình

1. Vào **Cài đặt (Settings)** > **Thiết bị & dịch vụ (Devices & services)**.
2. Chọn **Thêm bộ tích hợp (Add integration)** và tìm kiếm **Assist Canonicalizer**.
3. Chọn **Nhân viên hội thoại dự phòng (Fallback Conversation agent)**. Khi Assist Canonicalizer không thể xử lý yêu cầu một cách an toàn, bộ tích hợp sẽ chuyển nguyên văn yêu cầu tới nhân viên hội thoại này. Để tăng khả năng khôi phục, hãy chọn một nhân viên hội thoại có cách diễn giải ngôn ngữ khác, chẳng hạn như nhân viên hội thoại sử dụng LLM. Nhân viên hội thoại mặc định của Home Assistant vẫn được hỗ trợ, nhưng có thể gặp lại chính hạn chế đã khiến yêu cầu chuyển sang dự phòng.
4. Cấu hình **Độ tin cậy tối thiểu (Minimum Match Confidence)**: Điểm tổng hợp có trọng số của ứng viên phải đạt ngưỡng này mới được chấp nhận. Bạn nên bắt đầu với giá trị mặc định và dùng **Test Match** để xem điểm thực tế trước khi điều chỉnh.
5. Cấu hình **Khoảng cách độ tin cậy cơ sở (Base Confidence Margin)**: Xác định mức chênh lệch điểm thông thường giữa kết quả cao nhất và lựa chọn phù hợp tiếp theo thuộc ý định khác, giúp tránh thực thi khi câu lệnh còn mơ hồ. Kết quả khớp từ vựng chính xác và các chính sách có bằng chứng mạnh khác có thể giảm hoặc bỏ qua yêu cầu này trước khi hệ thống đánh giá cạnh tranh giữa các hành động. Nếu không có chính sách nới lỏng phù hợp, các hành động cạnh tranh, kể cả cặp đối nghịch như bật và tắt, phải đạt mức chênh lệch đầy đủ theo cấu hình.
6. _(Tùy chọn)_ Cấu hình **Bỏ qua bằng từ khóa nóng (Hot Word Bypass)**: Bật tính năng và thêm các từ khóa nóng tùy chỉnh (ví dụ `"Em gái"`). Đối với các câu hỏi phức tạp hoặc đàm thoại mở, tiền tố khớp từ khóa nóng ở độ tin cậy cao (mặc định $\ge 0.85$) sẽ ngăn hệ thống phân loại nhầm thành hành động điều khiển thiết bị, cắt bỏ tiền tố và chuyển thẳng câu lệnh tới nhân viên hội thoại dự phòng.
7. Vào **Cài đặt (Settings)** > **Trợ lý giọng nói (Voice assistants)**, mở **Đường ống Assist (Assist pipeline)** của bạn và tại mục **Nhân viên hội thoại (Conversation agent)** chọn **Assist Canonicalizer** từ danh sách nhân viên hội thoại.

> [!IMPORTANT]
> Assist Canonicalizer chỉ xử lý câu lệnh sau khi được cấu hình và chọn trong **Đường ống Assist** đang hoạt động.
>
> Hãy bắt đầu với các ngưỡng mặc định và điều chỉnh dựa trên kết quả thực tế. Nếu bộ chuẩn hóa chuyển tiếp dự phòng quá thường xuyên, hãy thử hạ `min_confidence`. Nếu chọn sai ý định, hãy tăng `min_confidence` và `min_margin`.

<!-- -->

> [!TIP]
> Assist Canonicalizer duy trì các chỉ mục và dữ liệu xếp hạng trong bộ nhớ đệm (RAM) để đảm bảo tốc độ phản hồi gần như tức thì. Do mỗi ngôn ngữ sử dụng một bộ nhớ đệm độc lập, mức chiếm dụng RAM sẽ tăng theo số lượng ngôn ngữ được cấu hình trong các **Đường ống Assist**. Để tối ưu tài nguyên hệ thống, bạn chỉ nên thiết lập những ngôn ngữ thực sự có nhu cầu sử dụng.

---

## Định tuyến ý định

Bạn có thể chọn những ý định Home Assistant được xử lý cục bộ và những yêu cầu cần chuyển tới nhân viên hội thoại dự phòng. Sau khi lưu, cấu hình có hiệu lực từ yêu cầu tiếp theo mà không cần tải lại tích hợp.

| Chế độ             | Cách xử lý                                                                                                    |
| ------------------ | ------------------------------------------------------------------------------------------------------------- |
| Tắt (mặc định)     | Giữ nguyên cách xử lý hiện tại. Danh sách đã lưu tạm thời không có hiệu lực.                                  |
| Danh sách chặn     | Chuyển các ý định đã chọn tới nhân viên hội thoại dự phòng. Các ý định khác vẫn qua các bước kiểm tra cục bộ. |
| Danh sách cho phép | Chỉ cho phép xử lý cục bộ các ý định đã chọn. Chuyển các ý định khác tới nhân viên hội thoại dự phòng.        |

Khi bật định tuyến, hãy chọn ít nhất một ý định và một nhân viên hội thoại dự phòng riêng. Mở lại biểu mẫu để cập nhật danh sách ý định đã đăng ký. Bạn có thể xóa hoặc giữ lại lựa chọn cũ nếu trình xử lý ý định đó tạm thời không khả dụng.

**Ngoại lệ khớp chính xác** cho phép xử lý cục bộ một ý định bị hạn chế nếu Home Assistant nhận diện được ý định đó ngay từ câu gốc ở chế độ khớp nghiêm ngặt. Riêng việc sửa câu thành công hoặc đạt điểm xếp hạng 1,0 chưa đủ để áp dụng ngoại lệ. Trường văn bản tự do như tên bài hát vẫn có thể khớp chính xác mẫu câu. Hãy tắt ngoại lệ nếu muốn luôn chuyển những yêu cầu này tới nhân viên hội thoại dự phòng.

> [!IMPORTANT]
> Hãy tắt **Ưu tiên xử lý lệnh cục bộ** (Prefer handling commands locally) trong **Đường ống Assist** (Assist pipeline) để Home Assistant không thực thi ý định trước khi chuyển câu lệnh đến tích hợp. Các tự động hóa kích hoạt bằng câu nói vẫn được ưu tiên. Trong tích hợp, tính năng bỏ qua bằng từ khóa nóng vẫn chạy trước và cắt bỏ tiền tố. Định tuyến ý định kiểm tra câu gốc và các phương án thực thi cục bộ, kể cả khi khôi phục. Nếu một phương án có thể thực thi bị chặn, nhân viên hội thoại dự phòng nhận nguyên văn câu lệnh. **Test Match** chỉ đánh giá độ khớp từ vựng; hãy xem `intent_routing_bypass` trong dữ liệu chẩn đoán.

## Cách hoạt động

Cách các câu lệnh được chuyển đến Assist Canonicalizer phụ thuộc vào tùy chọn **Ưu tiên xử lý lệnh cục bộ** trong **Đường ống Assist** của bạn:

- **Khi bật Ưu tiên xử lý lệnh cục bộ (mặc định trong Home Assistant)**: Home Assistant sẽ thử xử lý bằng bộ nhận diện HassIL tích hợp sẵn trước. Các câu lệnh khớp chính xác mẫu câu tích hợp sẵn sẽ được Home Assistant thực thi ngay mà không cần gọi đến bộ tích hợp này. Mọi câu lệnh mà HassIL không khớp được (bao gồm cả các lệnh điều khiển thông thường bị lỗi chính tả, thay đổi vị trí từ, diễn đạt tự do, cũng như các câu hỏi có tiền tố từ khóa nóng như `"Em gái, giải thích thuyết tương đối"`) sẽ được chuyển sang Assist Canonicalizer để chuẩn hóa hoặc chuyển tiếp dự phòng.
- **Khi tắt Ưu tiên xử lý lệnh cục bộ**: Home Assistant chuyển thẳng toàn bộ câu lệnh tới Assist Canonicalizer. Khi đó, bộ tích hợp sẽ kiểm tra **Bỏ qua bằng từ khóa nóng (Hot Word Bypass)** trước tiên, chạy một shortcut tới HassIL cho các câu lệnh chuẩn, và thực hiện xếp hạng chuẩn hóa đa tín hiệu cho các trường hợp còn lại.

Bên trong Assist Canonicalizer, luồng xử lý diễn ra như sau:

```mermaid
flowchart TD
    A[Nhập liệu từ người dùng] --> HW{Khớp từ khóa nóng bỏ qua?}
    HW -->|Có| HW_G[Nhân viên hội thoại dự phòng nhận câu lệnh đã cắt tiền tố]
    HW -->|Không| T{Ý định cần chuyển tới nhân viên hội thoại dự phòng?}
    T -->|Có| G
    T -->|Không| L{HassIL xử lý được yêu cầu gốc?}
    L -->|Có| H[Trả về kết quả từ Home Assistant]
    L -->|Không| B[Chuẩn hóa văn bản]
    B --> C[Tra cứu chỉ mục]
    C --> D[Xếp hạng đa tín hiệu]
    D --> E{Đạt ngưỡng tin cậy?}
    E -->|Đạt| P{Tiền kiểm nhận diện}
    E -->|Không đạt| G[Nhân viên hội thoại dự phòng nhận yêu cầu gốc]
    P -->|Ý định khả thi và được phép| F[Thực thi qua nhân viên hội thoại Home Assistant]
    P -->|Bị chặn| G
    P -->|Không hợp lệ hoặc trình kích hoạt câu| J{Câu khác đạt lại toàn bộ ngưỡng?}
    J -->|Có, tối đa 3 văn bản| P
    J -->|Không| G
    F -->|Thành công| H[Trả về kết quả từ Home Assistant]
    F -->|Bị từ chối| R{Có thể thử lại an toàn?}
    R -->|Không| G
    R -->|Có| Q{Câu khác đạt ngưỡng, vượt tiền kiểm và được phép?}
    Q -->|Có, thử một lần| K[Thực thi ứng viên khôi phục]
    Q -->|Không| G
    K -->|Thành công| H
    K -->|Thất bại| G
```

1. **Bỏ qua bằng từ khóa nóng (Tùy chọn)**: Lưu ý rằng tính năng này khác với từ đánh thức phần cứng (Wake Word dùng để bật micro như _Okay Nabu_): từ khóa nóng ở đây được nhận diện trực tiếp từ câu lệnh văn bản, bất kể được nhập bằng bàn phím hay chuyển đổi từ giọng nói (STT). Khi gặp câu hỏi mở, truy vấn kiến thức hoặc yêu cầu đàm thoại bắt đầu bằng tiền tố này (so khớp mờ với độ tin cậy mặc định $\ge 0.85$, hỗ trợ bỏ dấu phụ), hệ thống sẽ bỏ qua hoàn toàn việc tìm kiếm thiết bị nhà thông minh để tránh phân loại nhầm, tự động cắt bỏ tiền tố cùng dấu câu đầu dòng và chuyển thẳng câu hỏi tới nhân viên hội thoại dự phòng (ghi nhận lý do `hotword_matched` trong chẩn đoán). Nếu người dùng chỉ nhập hoặc nói riêng từ khóa nóng, văn bản gốc sẽ được giữ nguyên.

2. **Ưu tiên HassIL**: Khi bật **Ưu tiên xử lý lệnh cục bộ** (mặc định trong Home Assistant), các câu lệnh được chuyển hướng tới HassIL trước khi chuyển tới bộ tích hợp này. Khi tắt **Ưu tiên xử lý lệnh cục bộ**, bộ tích hợp mô phỏng lại đúng logic này bằng cách dùng một shortcut gửi trực tiếp câu lệnh gốc tới HassIL. Nếu HassIL xử lý thành công, kết quả được trả về ngay và các bước chuẩn hóa tiếp theo được bỏ qua; nếu HassIL không nhận diện được, quá trình chuẩn hóa bắt đầu.

3. **Chuẩn hóa văn bản (Text Normalization)**: Chuẩn hóa ký tự theo NFKC, chuyển chữ hoa thành chữ thường theo Unicode, loại bỏ dấu câu và thu gọn khoảng trắng. Quy trình giống nhau được áp dụng cho câu lệnh đầu vào và các câu ứng viên.

4. **Tra cứu chỉ mục (Index Lookup)**: Câu lệnh đã chuẩn hóa được tra cứu trong chỉ mục của ngôn ngữ hiện tại, bao gồm:
   - **Ý định tích hợp sẵn**: Các câu cố định và phần mở rộng mẫu câu có giới hạn từ cấu hình ngôn ngữ của Home Assistant.
   - **Câu lệnh tùy chỉnh**: Định nghĩa trong tệp YAML `custom_sentences/<lang>/`, tập lệnh ý định trong `configuration.yaml` hoặc tự động hóa câu lệnh được tạo từ giao diện.
   - **Thực thể**: Tên và bí danh của các thực thể được cung cấp cho Assist.
   - **Khu vực và tầng**: Tên và bí danh trong sổ đăng ký khu vực, tầng.

5. **Chấm điểm và xếp hạng đa tín hiệu (Multi-Signal Ranking)**: Mỗi ứng viên được đánh giá bằng bốn tín hiệu trước khi tính điểm tổng hợp:
   - **Độ tương đồng từ**: Đo mức khớp của từ và thứ tự xuất hiện, hỗ trợ lỗi chính tả hoặc thay đổi vị trí từ.
   - **So khớp mẫu ký tự**: So sánh các nhóm ba ký tự chồng lấn để nhận diện cách viết tương tự.
   - **Độ liên quan từ khóa**: BM25 đánh giá mức độ quan trọng và tính đặc trưng của từng từ trong câu lệnh.
   - **Ngữ cảnh ý định**: Ưu tiên ứng viên có loại ý định, chẳng hạn bật đèn hoặc đặt nhiệt độ, phù hợp với các kết quả hàng đầu.

6. **Kiểm tra độ tin cậy (Confidence Gate)**: Đánh giá ứng viên đứng đầu dựa trên các ngưỡng đã cấu hình:
   - **Ngưỡng độ tin cậy**: Điểm số cuối cùng của ứng viên phải vượt qua ngưỡng sàn `min_confidence`.
   - **Khoảng cách độ tin cậy**: Thông thường, ứng viên phải dẫn trước đối thủ phù hợp tiếp theo thuộc ý định khác ít nhất `min_margin`. Kết quả khớp từ vựng chính xác có thể bỏ qua khoảng cách này; các chính sách có bằng chứng mạnh khác có thể giảm yêu cầu trước khi đánh giá cạnh tranh giữa các hành động. Nếu không có chính sách phù hợp, các cặp đối nghịch đã biết như bật/tắt, mở/đóng và khóa/mở khóa phải đạt mức chênh lệch đầy đủ. Quyết định và khoảng cách thực tế được hiển thị trong dữ liệu chẩn đoán.

7. **Tiền kiểm, thực thi và khôi phục có giới hạn**: Khi ứng viên vượt qua bộ lọc độ tin cậy, hệ thống tiến hành quy trình xác thực và thực thi theo nhiều giai đoạn:
   - **Tiền kiểm nhận diện theo trạng thái thực tế (Live Recognition Preflight)**: Câu lệnh được kiểm tra bằng bộ nhận diện ý định tích hợp sẵn của Home Assistant để xác nhận có thể thực thi. Nếu không hợp lệ, chẳng hạn tham chiếu đến khu vực hoặc thiết bị không tồn tại, ứng viên sẽ bị loại và hệ thống đánh giá danh sách còn lại, tối đa ba câu khác nhau. Nếu không có phương án khả thi, yêu cầu được chuyển sang nhân viên hội thoại dự phòng.
   - **Thực thi trực tiếp**: Nếu tiền kiểm thành công, câu lệnh được gửi đến nhân viên hội thoại mặc định của Home Assistant (HassIL) để thực thi.
   - **Khôi phục có giới hạn sau thực thi (Bounded Post-Execution Recovery)**: Nếu câu lệnh bị từ chối trước khi bộ xử lý ý định chạy, chẳng hạn trả về `no_intent_match` hoặc `no_valid_targets` do không tìm thấy thực thể, hệ thống có thể khôi phục một lần. Hệ thống loại các lệnh trùng lặp và thử ứng viên phù hợp tiếp theo vẫn đạt ngưỡng tin cậy. Lỗi phát sinh bên trong bộ xử lý ý định không kích hoạt khôi phục và yêu cầu sẽ được chuyển sang dự phòng.

8. **Chuyển tiếp dự phòng (Fallback)**: Khi kích hoạt bỏ qua bằng từ khóa nóng, bộ tích hợp chuyển câu lệnh đã cắt tiền tố tới nhân viên hội thoại dự phòng đã cấu hình. Đối với các trường hợp dự phòng khác (không tìm được ứng viên đủ an toàn, không đủ điều kiện khôi phục hoặc thực thi thất bại), bộ tích hợp sẽ chuyển nguyên văn yêu cầu gốc ban đầu.

---

## Kết quả đo kiểm

Benchmark `managed_live` chạy mỗi truy vấn hai lần trên cùng một môi trường Home Assistant: một lần trực tiếp qua HassIL và một lần qua đường dẫn trực tiếp của Assist Canonicalizer. Để phản ánh đúng thứ tự xử lý thực tế, kết quả Assist Canonicalizer được tính theo kết quả HassIL khi HassIL xử lý chính xác; chỉ khi HassIL thất bại mới dùng kết quả của đường dẫn chuẩn hóa. Cách tính này mô phỏng cả hai đường dẫn ưu tiên HassIL: lượt nhận diện ý định cục bộ của Home Assistant khi bật **Ưu tiên xử lý lệnh cục bộ** và shortcut của Assist Canonicalizer khi tắt tùy chọn này. Cả hai lượt chạy đều được đối chiếu với dữ liệu kiểm soát có thể thực thi để đánh giá ý định, tham số và mục tiêu.

### Kết quả tổng quan

<!-- BENCHMARK_OVERALL_START -->

> Phiên bản phụ thuộc benchmark: `Python` 3.14.11, `homeassistant` 2026.12.3, `hassil` 3.13.1, `home-assistant-intents` 2026.12.1.

| Chế độ         | Assist Canonicalizer | HassIL trực tiếp | Mức tăng (%p) | Khôi phục | Ngăn hồi quy | Nhận diện sai | Dự phòng | P50 ms | P95 ms |
| :------------- | -------------------: | ---------------: | ------------: | --------: | -----------: | ------------: | -------: | -----: | -----: |
| `managed_live` |            **93.2%** |            49.8% |         +43.4 |       268 |            3 |          0.3% |     6.5% |   84.2 |  230.3 |

<!-- BENCHMARK_OVERALL_END -->

> `Độ chính xác`, `Nhận diện sai` và `Dự phòng` là ba kết quả loại trừ lẫn nhau của luồng ưu tiên HassIL; tổng các tỷ lệ đạt 100% trước khi làm tròn. `Ngăn hồi quy` đếm số lượng truy vấn được HassIL xử lý chính xác dù đường dẫn Assist Canonicalizer không đạt tiêu chí thành công.
>
> Độ trễ trong bảng đo kiểm phản ánh lượt chạy riêng lẻ của từng câu lệnh khi chưa kích hoạt bộ nhớ đệm động. Khi sử dụng thực tế với các khẩu lệnh quen thuộc, bộ nhớ đệm giúp tốc độ phản hồi nhanh tương đương HassIL. Bạn có thể kiểm chứng độ trễ khi có bộ nhớ đệm cho các câu lệnh được nhận diện thành công bằng tùy chọn `--warmup 1` (các câu lệnh không nhận diện được hoặc chuyển sang dự phòng sẽ không lưu đệm và vẫn chạy độc lập).

### Chi tiết theo từng ngôn ngữ

<!-- BENCHMARK_LANGS_START -->

| Ngôn ngữ | Assist Canonicalizer | HassIL trực tiếp | Mức tăng (%p) | Khôi phục | Ngăn hồi quy | Nhận diện sai | Dự phòng | P50 ms | P95 ms |
| :------- | -------------------: | ---------------: | ------------: | --------: | -----------: | ------------: | -------: | -----: | -----: |
| EN       |            **95.9%** |            49.6% |         +46.3 |        56 |            0 |          0.0% |     4.1% |   56.7 |  193.9 |
| DE       |            **91.1%** |            48.8% |         +42.3 |        52 |            1 |          0.8% |     8.1% |  110.6 |  223.4 |
| FR       |            **92.4%** |            49.6% |         +42.9 |        51 |            1 |          0.0% |     7.6% |   96.5 |  268.2 |
| NL       |            **90.2%** |            50.0% |         +40.2 |        53 |            1 |          0.8% |     9.1% |   85.2 |  334.2 |
| VI       |            **96.7%** |            51.2% |         +45.5 |        56 |            0 |          0.0% |     3.3% |   49.3 |  172.3 |

<!-- BENCHMARK_LANGS_END -->

> [!NOTE]
> Bộ dữ liệu được chủ ý xây dựng với tỷ lệ gần cân bằng giữa các trường hợp phù hợp với HassIL trực tiếp (khớp chính xác, ý định tích hợp sẵn và từ đệm được hỗ trợ) và các trường hợp thử thách mà HassIL trực tiếp được kỳ vọng không nhận diện (câu bị biến đổi, thiếu hoặc thừa từ, lỗi chính tả, thử thách ngữ nghĩa và cách diễn đạt tương đương). Thành phần này là lý do kết quả HassIL trực tiếp ở mức khoảng 50% trong bài đo kiểm được theo dõi. Đây là đặc điểm thiết kế của bộ dữ liệu, không phải tỷ lệ thành công dự kiến cho mọi hệ thống Home Assistant.
>
> Kết quả độ chính xác có thể tái tạo với môi trường kiểm thử cố định (fixture) gồm 3 tầng, 12 khu vực và 60 thực thể được cung cấp cho Assist. Độ trễ phụ thuộc vào phần cứng; nên so sánh báo cáo `managed_live` trước và sau thay đổi trên cùng một máy. Mặc định bài kiểm thử đo các lượt gọi riêng lẻ; bạn có thể thêm `--warmup 1` để đo tốc độ khi trúng bộ nhớ đệm cho các câu lệnh được nhận diện thành công.
>
> Báo cáo chi tiết và dữ liệu JSON thô được tạo trong `scratch/` và không được đưa vào kho mã nguồn. Việc tách dữ liệu sinh tự động giúp pull request gọn và dễ xem xét hơn.

Để tái tạo bài đo kiểm hiệu năng từ [`tests/real_world/`](tests/real_world/), chạy lệnh:

```bash
uv sync --locked --all-groups
uv run --locked tools/benchmark.py
```

Để tìm hiểu môi trường kiểm thử được quản lý, cách so sánh đường cơ sở và định dạng báo cáo, xem [`tools/ha_dev/README.md`](tools/ha_dev/README.md). Công cụ `tools/benchmark_offline.py` dành cho chẩn đoán ngoại tuyến và đo kiểm tập trung; kết quả của công cụ này không đại diện cho độ chính xác khi vận hành thực tế.

Các ngôn ngữ được xác thực theo hai cấp độ:

- **Ngôn ngữ được đánh giá độ chính xác (Accuracy-Gated)**: Tiếng Đức, Anh, Pháp, Hà Lan và Việt Nam được đánh giá bằng bộ dữ liệu thực tế được duy trì trong kho mã nguồn.
- **Ngôn ngữ được kiểm tra tương thích (Compatibility Smoke-Tested)**: Các ngôn ngữ khác do `home-assistant-intents` cung cấp đều trải qua kiểm tra tự động để xác nhận chỉ mục có thể tải và xử lý mẫu câu mà không gặp lỗi. Kiểm tra này không đánh giá độ chính xác ngữ nghĩa.

---

## Các hành động trong Công cụ

Tất cả các hành động của bộ tích hợp đều có thể truy cập từ **Công cụ** > **Hành động** (Tools > Actions) trong Home Assistant (trong các phiên bản Home Assistant cũ hơn: **Công cụ nhà phát triển** > **Hành động** (Developer Tools > Actions)).

Khi kết quả không như mong đợi, các hành động này cho biết câu lệnh đã được chuẩn hóa và xếp hạng ra sao, chỉ mục hiện có gì và vì sao hệ thống chuyển sang dự phòng. Nhờ đó, bạn có thể xác định bước xảy ra vấn đề thay vì phải phỏng đoán.

### Đặt nhân viên hội thoại dự phòng

**Hành động**: `assist_canonicalizer.set_fallback_agent`

Thay đổi nhân viên hội thoại dự phòng cho các yêu cầu tiếp theo. Lựa chọn này được lưu vào tùy chọn của bộ tích hợp và có hiệu lực ngay mà không cần tải lại, phù hợp với các tự động hóa chuyển đổi nhân viên hội thoại theo điều kiện hiện tại.

| Trường     | Bắt buộc | Mô tả                                      |
| ---------- | -------- | ------------------------------------------ |
| `agent_id` | Có       | Nhân viên hội thoại được dùng làm dự phòng |

Phản hồi tùy chọn cho biết `fallback_agent_id`, `previous_fallback_agent_id` và `changed`. Giá trị `changed` là `true` khi Home Assistant đã cập nhật mục cấu hình được lưu, hoặc `false` khi mục đó đã giống hệt.

### Thử nghiệm so khớp

**Hành động**: `assist_canonicalizer.test_match`

Chạy bước xếp hạng từ vựng cho văn bản đầu vào và trả về điểm số cùng bằng chứng của bộ lọc độ tin cậy. Hành động này hỗ trợ kiểm tra kết quả so khớp và điều chỉnh ngưỡng; nó không chạy bước nhận diện ý định theo trạng thái thực tế của Home Assistant.

| Trường     | Bắt buộc | Mô tả                                                       |
| ---------- | -------- | ----------------------------------------------------------- |
| `text`     | Có       | Câu lệnh đầu vào cần thử nghiệm                             |
| `language` | Không    | Mã ngôn ngữ (dùng ngôn ngữ của Home Assistant nếu để trống) |

**Kết quả trả về bao gồm**:

- `normalized_text`: Dạng câu lệnh sau khi chuẩn hóa.
- `candidate_count`: Số ứng viên tĩnh trong chỉ mục ngôn ngữ.
- `dynamic_candidate_count`: Số ứng viên động (dynamic candidates) được tạo từ dữ liệu sổ đăng ký cho yêu cầu này.
- `evaluation`: Phạm vi đánh giá và thông tin cho biết hành động này không chạy bước nhận diện ý định theo trạng thái thực tế của Home Assistant.
- `top_candidates`: Danh sách ứng viên được xếp hạng, kèm dữ liệu tham số (slot), giá trị thay thế cho tham số ký tự đại diện (wildcard slot) và đối tượng `scores` chứa các khóa `rapidfuzz`, `char_ngram`, `bm25`, `intent`, `penalty` và `final`.
- `selected_candidate`: Ứng viên vượt qua các ngưỡng tin cậy, nếu có.
- `accepted`: Cho biết có ứng viên nào vượt qua các ngưỡng tin cậy hay không.
- `confidence_gate`: Các ngưỡng, chính sách chênh lệch điểm, bằng chứng về ứng viên cạnh tranh và lý do từ chối.

### Xây dựng lại chỉ mục

**Hành động**: `assist_canonicalizer.rebuild_index`

Kích hoạt thủ công quá trình quét dữ liệu và xây dựng lại chỉ mục câu lệnh cho một ngôn ngữ. Nếu đã có một lượt xây dựng lại đang chạy cho cùng ngôn ngữ, yêu cầu mới sẽ dùng chung lượt đó và chờ kết quả thay vì khởi chạy thêm một lượt.

| Trường     | Bắt buộc | Mô tả                                        |
| ---------- | -------- | -------------------------------------------- |
| `language` | Không    | Mã ngôn ngữ cần xây dựng lại dữ liệu chỉ mục |

**Phản hồi** bao gồm `language` đã chuẩn hóa, `candidate_count` của ngôn ngữ sau khi xây dựng và thời gian thực hiện trong `rebuild_latency_ms`.

### Xóa chỉ mục

**Hành động**: `assist_canonicalizer.clear_index`

Xóa chỉ mục trong bộ nhớ đệm của một ngôn ngữ cụ thể, hoặc của tất cả ngôn ngữ nếu để trống. Hành động này cũng xóa dữ liệu chỉ mục tương ứng trong kho lưu trữ của Home Assistant.

| Trường     | Bắt buộc | Mô tả                          |
| ---------- | -------- | ------------------------------ |
| `language` | Không    | Mã ngôn ngữ có chỉ mục cần xóa |

**Phản hồi** bao gồm mã `language` đã chuẩn hóa, `scope`, các ngôn ngữ đã xóa khỏi bộ nhớ đệm, số lượng ứng viên đã xóa và trạng thái bộ nhớ đệm còn lại.

### Chẩn đoán

**Hành động**: `assist_canonicalizer.diagnostics`

Trả về thông tin trạng thái hoạt động theo thời gian thực của bộ tích hợp, bao gồm:

- `total_cached_candidate_count`: Tổng số ứng viên trong tất cả chỉ mục ngôn ngữ đang lưu trong bộ nhớ.
- `cached_indexes`: Số ứng viên và phiên bản chỉ mục của từng ngôn ngữ đang lưu trong bộ nhớ.
- `last_query_latency_ms`: Thời gian xử lý của câu lệnh gần nhất (ms).
- `last_fallback_reason`: Lý do câu lệnh gần nhất bị chuyển tiếp dự phòng.
- `last_error`: Lỗi gần nhất ghi nhận được.
- `dynamic_candidate_count`: Số ứng viên động được tạo từ dữ liệu sổ đăng ký cho yêu cầu gần nhất.
- `pending_rebuild_languages`: Các ngôn ngữ đang trong quá trình xây dựng lại chỉ mục (chỉ phản ánh các tác vụ dựng lại chỉ mục, không đại diện cho toàn bộ tiến trình làm ấm nền).
- `registry_slot_counts`: Số giá trị từ sổ đăng ký có sẵn cho từng loại slot, chẳng hạn như tên thực thể hoặc khu vực.
- `dynamic_candidate_generation`: Trạng thái và giới hạn của quá trình tạo ứng viên động.
- `subscribed_intent_source_counts`: Số ý định theo từng nguồn nhân viên hội thoại đã đăng ký.

### Xuất danh sách ứng viên

**Hành động**: `assist_canonicalizer.dump_candidates`

Trả về thông tin chi tiết về nhóm ứng viên của một ngôn ngữ, bao gồm thống kê theo nguồn và ý định, số lượng giá trị từ sổ đăng ký và một phần danh sách ứng viên. Hành động này hữu ích khi cần kiểm tra vì sao một câu lệnh có hoặc không xuất hiện trong chỉ mục.

| Trường     | Bắt buộc | Mô tả                                                                                     |
| ---------- | -------- | ----------------------------------------------------------------------------------------- |
| `language` | Không    | Mã ngôn ngữ cần kiểm tra                                                                  |
| `rebuild`  | Không    | Nếu là `true`, bắt buộc xây dựng lại chỉ mục trước khi trả về dữ liệu (mặc định: `false`) |

Phản hồi có cùng cấu trúc cho mọi giá trị `index_status`: `missing`, `cached` hoặc `rebuilt`. Nội dung bao gồm thời gian xây dựng lại, thống kê theo ý định và nguồn ứng viên, số lượng giá trị từ sổ đăng ký cho từng slot và một phần danh sách ứng viên. `candidate_sample.truncated` cho biết danh sách này đã được rút gọn và chỉ mục vẫn còn các ứng viên khác.

---

## Kiểm soát độ tin cậy và chuyển tiếp dự phòng

Bộ tích hợp sử dụng hai ngưỡng cấu hình để quyết định có chấp nhận ứng viên đứng đầu hay không:

**Độ tin cậy tối thiểu (Minimum Match Confidence - `min_confidence`)**: Điểm tổng hợp có trọng số của ứng viên dẫn đầu phải lớn hơn hoặc bằng giá trị này. Điểm dao động từ `0.0` (không khớp) đến `1.0` (điểm tổng hợp tối đa).

**Khoảng cách độ tin cậy cơ sở (Base Confidence Margin - `min_margin`)**: Mức chênh lệch thông thường so với ứng viên cạnh tranh phù hợp tiếp theo. Các chính sách khớp từ vựng chính xác, điểm tin cậy cao và bằng chứng an toàn khác được đánh giá trước nên có thể giảm hoặc bỏ qua yêu cầu này ngay cả khi có cạnh tranh giữa các hành động. Nếu không có chính sách nới lỏng phù hợp, các hành động cạnh tranh, kể cả hành động đối nghịch đã biết, phải đạt đầy đủ mức chênh lệch đã cấu hình. **Diagnostics** và **Test Match** hiển thị chính sách đang áp dụng; dữ liệu ứng viên không bảo đảm lệnh sẽ thực thi, vì bước nhận diện theo trạng thái thực tế chỉ chạy trong luồng hội thoại Assist thông thường.

Khi câu lệnh bị **chuyển tiếp dự phòng (fallback)**, nguyên nhân cụ thể sẽ được lưu lại trong bảng chẩn đoán dưới các mã sau:

| Lý do                  | Ý nghĩa                                                                                                   |
| ---------------------- | --------------------------------------------------------------------------------------------------------- |
| `hotword_matched`      | Câu lệnh khớp với tiền tố từ khóa nóng đã cấu hình và được chuyển thẳng tới nhân viên hội thoại dự phòng. |
| `low_confidence`       | Không có câu lệnh ứng viên nào đạt ngưỡng điểm `min_confidence`.                                          |
| `low_margin`           | Điểm của ứng viên đứng đầu và ứng viên tiếp theo thuộc ý định khác quá sát nhau (dưới `min_margin`).      |
| `empty_index`          | Chỉ mục câu lệnh của ngôn ngữ hiện tại chưa được xây dựng.                                                |
| `validation_failed`    | Lệnh không vượt qua tiền kiểm, hoặc cả lượt thực thi chính và khôi phục đều thất bại.                     |
| `ranking_failed`       | Xảy ra lỗi xử lý trong bước chấm điểm và xếp hạng.                                                        |
| `unexpected_exception` | Gặp lỗi nghiêm trọng không xác định trong quá trình thực thi.                                             |

Bạn có thể kiểm tra lý do dự phòng của câu lệnh gần nhất bằng cách chạy hành động **Diagnostics**.

---

## Khắc phục sự cố và gỡ lỗi

Trước khi điều chỉnh ngưỡng, hãy kiểm tra trạng thái hoạt động và các ứng viên hiện có, sau đó xem bằng chứng xếp hạng cho đúng câu lệnh gặp lỗi. Cách này giúp tránh cải thiện một câu lệnh nhưng lại làm giảm độ tin cậy của câu khác.

### Các sự cố thường gặp

**Bộ chuẩn hóa luôn chuyển sang dự phòng và không bao giờ so khớp thành công.**

1. Dùng **Diagnostics** để kiểm tra `last_fallback_reason`. Nếu là `hotword_matched`, câu lệnh khớp với tiền tố từ khóa nóng đã cấu hình và đã được chủ động chuyển thẳng tới nhân viên hội thoại dự phòng (bỏ qua luồng chuẩn hóa hoặc xếp hạng chính).
2. Nếu là `empty_index`, chỉ mục chưa được tạo. Khi khởi động hoặc tải lại, bộ tích hợp xây dựng trước chỉ mục cho các ngôn ngữ đã cấu hình trong **Đường ống Assist**. Nếu `empty_index` vẫn xuất hiện, có thể không có **Đường ống Assist** hoặc ngôn ngữ mặc định phù hợp, hoặc quá trình xây dựng nền chưa hoàn tất. Bạn có thể chạy **Rebuild Index** theo cách thủ công.
3. Nếu lý do là `low_confidence`, ngưỡng `min_confidence` bạn đặt có thể quá cao. Hãy thử hạ thấp cấu hình này xuống. Bạn nên dùng công cụ **Test Match** để xem điểm số thực tế của các câu lệnh mẫu.
4. Nếu lý do là `validation_failed`, câu lệnh được chọn đã thất bại khi tiền kiểm, hoặc cả lượt thực thi chính lẫn khôi phục đều không thành công. Bạn hãy sử dụng công cụ **Test Match** để phân tích cách chấm điểm và **Dump Candidates** để kiểm tra các câu lệnh được đăng ký cho ngôn ngữ đó.

**Mẫu câu tùy chỉnh của tôi không được nhận diện.**

1. Kiểm tra cấu hình mẫu câu tùy chỉnh trong `config/custom_sentences/<lang>/`, tập lệnh ý định trong `configuration.yaml` hoặc tự động hóa từ giao diện. Đảm bảo mã ngôn ngữ được khai báo đúng.
2. Chạy **Dump Candidates** với `rebuild: true` cho ngôn ngữ cần kiểm tra. Xem `candidate_source_counts`: nếu `custom_sentence` bằng 0 hoặc không xuất hiện, các tệp YAML có thể chưa được tải.
3. Chắc chắn các tệp YAML tuân thủ đúng [cú pháp mẫu câu của Home Assistant](https://www.home-assistant.io/voice_control/custom_sentences/).
4. Chạy hành động **Rebuild Index** để làm mới lại cơ sở dữ liệu sau khi sửa đổi các tệp cấu hình mẫu câu.

**Bộ tích hợp xử lý chậm ở câu lệnh đầu tiên.**

Độ trễ ở lượt gọi đầu tiên (cold-start delay) đã được loại bỏ trong điều kiện bình thường nhờ cơ chế nạp trước vào bộ nhớ đệm (pre-warm) chủ động chạy nền khi khởi động và sau khi tải lại. Quá trình này chuẩn bị sẵn chỉ mục chính, mẫu câu ý định động và chỉ mục tham số (slot) của thực thể cho mọi ngôn ngữ được cấu hình trong **Đường ống Assist**. Đối với nhân viên hội thoại mặc định, tích hợp sẽ cố gắng chuẩn bị trước bộ nhớ đệm khi có nhân viên hội thoại tương thích hỗ trợ `async_prepare`; các lỗi phát sinh trong quá trình này (nếu có) sẽ được tự động bỏ qua để tránh làm gián đoạn việc khởi động, do đó bộ nhớ đệm của nhân viên hội thoại có thể chưa sẵn sàng trong một số trường hợp.

Nếu bạn vẫn thấy độ trễ ở câu lệnh đầu tiên:

1. **Quá trình làm ấm chưa hoàn tất**: Nếu câu lệnh được gửi ngay khi Home Assistant vừa khởi động xong hoặc ngay sau khi tải lại tích hợp, tác vụ làm ấm nền có thể vẫn đang chạy. Lưu ý rằng trường `pending_rebuild_languages` trong kết quả **Diagnostics** chỉ báo cáo các tác vụ xây dựng lại chỉ mục đang chạy chứ không phản ánh toàn bộ tiến trình làm ấm nền; trường này có thể trống trong khi các công việc làm ấm khác (như chuẩn bị xếp hạng và chuẩn bị nhân viên hội thoại mặc định) vẫn đang tiếp diễn.
2. **Ngôn ngữ chưa được cấu hình**: Các ngôn ngữ nằm ngoài danh sách **Đường ống Assist** đã cấu hình sẽ chỉ được khởi tạo và lưu vào bộ nhớ đệm theo yêu cầu (lazy build) ở lần gọi đầu tiên.

Trong điều kiện bình thường, các truy vấn tiếp theo sẽ sử dụng bộ nhớ đệm trong RAM và phản hồi với độ trễ tối thiểu.

> [!TIP]
> Cơ chế lưu bộ nhớ đệm trong RAM giúp giảm thiểu độ trễ xử lý, nhưng mỗi chỉ mục ngôn ngữ sẽ tiêu tốn thêm dung lượng bộ nhớ. Nếu thấy mức chiếm dụng RAM cao hơn mong muốn, bạn có thể kiểm tra lại các **Đường ống Assist**, bỏ bớt những ngôn ngữ không cần thiết và chạy **Clear Index** cho từng ngôn ngữ đã bỏ để giải phóng bộ nhớ đệm của ngôn ngữ đó.

**Tôi mới cập nhật thực thể/khu vực/tầng nhưng bộ chuẩn hóa chưa nhận diện.**

Assist Canonicalizer theo dõi thay đổi trong sổ đăng ký thực thể, khu vực và tầng của Home Assistant. Các thay đổi liên tiếp được gộp trong khoảng 5 giây trước khi chỉ mục được xây dựng lại. Nếu dữ liệu chưa cập nhật, hãy đợi vài giây hoặc chạy **Rebuild Index**.

### Quy trình chẩn đoán lỗi

Để khắc phục sự cố một cách bài bản, hãy thực hiện theo các bước sau:

1. **Kiểm tra trạng thái chung**: Chạy **Diagnostics** và xem `cached_indexes`, `last_query_latency_ms` cùng `last_fallback_reason`.
2. **Kiểm tra chỉ mục**: Chạy **Dump Candidates** với `rebuild: true` để xem thống kê theo nguồn, mức độ phủ của ý định và phần mẫu ứng viên có giới hạn.
3. **Phân tích câu lệnh lỗi**: Chạy **Test Match** với đúng câu lệnh gặp sự cố. Xem đối tượng `scores` trong từng phần tử `top_candidates` (`rapidfuzz`, `char_ngram`, `bm25`, `intent`, `penalty` và `final`) cùng `confidence_gate`.
4. **Kiểm tra việc chuyển tiếp dự phòng**: Nếu bộ chuẩn hóa chuyển yêu cầu sang nhân viên hội thoại dự phòng, dùng **Test Match** để xem quyết định xếp hạng, sau đó xem dấu vết Assist (Assist trace) hoặc nhật ký để biết kết quả của nhân viên hội thoại dự phòng. Ứng viên phù hợp nhưng chỉ thấp hơn ngưỡng một chút có thể là cơ sở để điều chỉnh cẩn trọng; nếu cả hai luồng đều cho kết quả kém, nguồn ý định có thể chưa bao phủ câu lệnh.
5. **Tinh chỉnh các ngưỡng lọc**: Dựa trên điểm số phân tích từ **Test Match**, điều chỉnh các tham số `min_confidence` và `min_margin` trong phần cấu hình tích hợp, sau đó chạy lại **Test Match** để kiểm chứng.
6. **Xem nhật ký hệ thống**: Tra cứu các dòng nhật ký Home Assistant liên quan đến miền `assist_canonicalizer`.

---

## Yêu cầu hệ thống

- **Home Assistant** `>= 2024.12.0`
- Bộ tích hợp yêu cầu miền `conversation` và thành phần `assist_pipeline`. Có thể dùng với các nhân viên hội thoại được Home Assistant hỗ trợ.

---

## Chất lượng mã nguồn và bảo mật

Vì câu lệnh giọng nói có thể điều khiển thiết bị thật, mỗi thay đổi cần được kiểm tra không chỉ ở trường hợp thành công mà cả cách xử lý lỗi và thông tin chẩn đoán. Dự án kết hợp công cụ tự động với việc xem xét mã nguồn để phát hiện lỗi hồi quy, hành vi không an toàn và những giả định không còn đúng với phần triển khai hiện tại.

- **Quy trình xác thực**: Lệnh xác thực chung của kho mã nguồn kiểm tra tính nhất quán của các thư viện phụ thuộc, định dạng, quy tắc mã nguồn (lint), kiểu dữ liệu, độ bao phủ của docstring và hành vi:
  - **[Ruff](https://github.com/astral-sh/ruff)**: Định dạng và kiểm tra mã nguồn Python.
  - **[Ty](https://github.com/astral-sh/ty)** và **[Pyright](https://github.com/Microsoft/pyright)**: Hai công cụ kiểm tra kiểu tĩnh (static type checking) bổ trợ cho nhau.
  - **[Pytest](https://github.com/pytest-dev/pytest)**: Kiểm thử hành vi và lỗi hồi quy (regression testing).
  - **[Interrogate](https://github.com/econchick/interrogate)**: Kiểm tra mức độ bao phủ của docstring (docstring coverage).
  - **[Prettier](https://github.com/prettier/prettier)**: Duy trì định dạng nhất quán cho các tệp tài liệu và cấu hình.
- **Phân tích tĩnh và bảo mật (Static Analysis and Security)**: [CodeQL](https://codeql.github.com) quét kho mã nguồn để tìm các mẫu lỗ hổng mà công cụ hỗ trợ phát hiện.
- **Hỗ trợ xem xét mã nguồn**: [CodeRabbit AI](https://coderabbit.ai) và [Sourcery AI](https://sourcery.ai) cung cấp thêm đề xuất. Mỗi phát hiện được đối chiếu với mã nguồn hiện tại trước khi chấp nhận thay đổi.

Trước khi mở pull request, hãy chạy cùng lệnh xác thực được dùng trong kho mã nguồn:

```bash
uv run --locked tools/validate.py
```

> [!NOTE]
> Việc các công cụ báo thành công là bằng chứng hữu ích, nhưng không thay thế cho việc hiểu luồng mã nguồn bị ảnh hưởng. Các đề xuất tự động chỉ mang tính tham khảo; mỗi cách sửa vẫn phải được kiểm tra với mã nguồn hiện tại.

---

## Đóng góp

Mọi đóng góp, dù nhỏ, đều được hoan nghênh. Một câu lệnh giúp tái hiện lỗi trong một ngôn ngữ, một đoạn hướng dẫn dễ hiểu hơn hoặc một kiểm thử hồi quy đúng trọng tâm đều có thể hữu ích không kém một thay đổi mã nguồn.

Những hình thức đóng góp đặc biệt hữu ích gồm:

- **Báo cáo lỗi hữu ích**: Cung cấp phiên bản Home Assistant và bộ tích hợp, ngôn ngữ, nguyên văn câu lệnh, kết quả mong đợi, kết quả thực tế và thông tin chẩn đoán liên quan. Hãy xóa tên thực thể riêng tư hoặc thông tin về ngôi nhà trước khi chia sẻ.
- **Hỗ trợ ngôn ngữ**: Chia sẻ cách diễn đạt tự nhiên, bí danh và trường hợp biên từ quá trình sử dụng thực tế. Thay đổi cho bộ dữ liệu kiểm thử đa ngôn ngữ sẽ hữu ích hơn khi có ý định, tham số và câu lệnh chuẩn mong đợi.
- **Tài liệu và trải nghiệm sử dụng**: Cải thiện hướng dẫn thiết lập, khắc phục sự cố hoặc bản dịch nếu có nội dung khó tìm hay khó hiểu.
- **Mã nguồn và kiểm thử**: Giữ thay đổi tập trung, giải thích hành vi cần sửa và bổ sung kiểm thử hồi quy khi phù hợp.

> [!IMPORTANT]
> Môi trường phát triển của dự án là **Linux**. Nếu dùng Windows, hãy cài đặt [WSL (Windows Subsystem for Linux)](https://learn.microsoft.com/vi-vn/windows/wsl/install), vì bộ kiểm thử và công cụ phát triển được thiết kế để chạy trên Linux.
>
> Các thư viện phụ thuộc và tiến trình thực thi của dự án được quản lý thông qua `uv`.

Nếu bạn phát hiện lỗi hoặc muốn trao đổi về một thay đổi trong cách hoạt động, hãy bắt đầu bằng cách [mở issue](https://github.com/luuquangvu/assist-canonicalizer/issues). Nếu muốn đóng góp mã nguồn, hãy fork kho lưu trữ, mở pull request với phạm vi rõ ràng và đảm bảo thay đổi vượt qua các [bước kiểm tra chất lượng](#chất-lượng-mã-nguồn-và-bảo-mật).

---

## Giấy phép

Dự án được phát hành dưới **Giấy phép MIT**. Xem tệp [LICENSE](LICENSE) để biết thêm thông tin chi tiết.

---

## Hỗ trợ dự án

Bạn có thể hỗ trợ dự án bằng cách sử dụng bộ tích hợp, báo cáo rõ ràng các trường hợp biên, bổ sung cách diễn đạt cho các ngôn ngữ hoặc chia sẻ dự án với những người dùng Home Assistant khác. Phản hồi từ thực tế giúp phát hiện những nhu cầu mà dữ liệu kiểm thử có thể bỏ sót.

Nếu muốn hỗ trợ thêm chi phí duy trì, bạn cũng có thể đóng góp tài chính, nhưng điều này hoàn toàn không bắt buộc. Cảm ơn bạn đã sử dụng và đóng góp cho dự án. ❤️

[![Donate via PayPal](https://img.shields.io/badge/Ủng%20hộ-PayPal-blue.svg?style=for-the-badge&logo=paypal)](https://www.paypal.me/luuquangvu89)
