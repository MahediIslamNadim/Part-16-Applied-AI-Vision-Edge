# Lesson 12: Neuromorphic Vision, Event Cameras, Quantization-Aware Training ও Edge AI Compilers — মানুষের চোখের মতো বিদ্যুৎ-সাশ্রয়ী ও আলোর গতির ভিশন

> **এক লাইনের মূল কথা:** সাধারণ ক্যামেরার মতো প্রতি সেকেন্ডে অপ্রয়োজনীয় স্থির ছবি না তুলে কেবল পরিবর্তন (Event) শনাক্ত করা এবং Quantization-Aware Training ও Edge AI Compiler ব্যবহার করে কীভাবে ক্ষুদ্র ESP চিপ বা ড্রোনে আলোর গতির, অতি কম বিদ্যুতের Computer Vision চালানো যায়, তা আয়ত্ত করা।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-16-Applied-AI-Vision-Edge` |
| **Difficulty Tier** | `Level 0: Kids -> Level 3: Engineer / PhD+` |
| **আনুমানিক সময়** | `৫০ মিনিট পড়া + ৯০ মিনিট Build Challenge` |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 11: Edge VLM, VLA ও Neural Audio](../11-multimodal-edge-ai-vla-and-neural-audio/lesson-11-vla-models-edge-vlm-neural-audio-and-low-power-esp-ai.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-07-PCB-and-Embedded`, `Part-11-Drones-and-Aerodynamics`, `Part-15-AI-Math-and-Deep-Learning` |
| **Audio / Visual লিংক** | [Lesson 12 অডিও স্ক্রিপ্ট](lesson-12-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** একটা মৌমাছি বা ফড়িংয়ের মস্তিষ্ক সরিষার দানার চেয়েও ছোট, আর তার শক্তি খরচ হয় মাত্র কয়েক মাইক্রোওয়াট। তবুও সে ঝোড়ো বাতাসের মধ্যে ঘণ্টায় ৩০ কিলোমিটার বেগে উড়ে গিয়ে ঠিক ফুলের ওপর ল্যান্ড করে বা হাত দিয়ে মারতে গেলে এক মিলিসেকেন্ডে সরে যায়। অথচ আমাদের আধুনিক ড্রোনে ৩০ FPS বা ৬০ FPS ক্যামেরা আর শক্তিশালী প্রসেসর লাগিয়েও দ্রুতগামী বল বা পাখি এড়িয়ে যেতে গেলে ছবি ঝাপসা (Motion Blur) হয়ে যায় এবং ব্যাটারি ১৫ মিনিটেই শেষ হয়ে যায়! প্রকৃতির চোখ আর আমাদের সাধারণ ক্যামেরার মধ্যে আসলে মূল পার্থক্যটা কোথায়?
* **প্রচলিত ভুল ধারণা (Common Myth):** মানুষ মনে করে ভালো Computer Vision মানেই বেশি মেগাপিক্সেল (যেমন 4K ক্যামেরা) আর বেশি FPS (যেমন 240 FPS) এবং বিশাল GPU। বাস্তবে, স্থির ব্যাকগ্রাউন্ডের লাখ লাখ পিক্সেল প্রতি সেকেন্ডে বারবার প্রসেস করা মানে ৯৫% বিদ্যুৎ ও সময় নষ্ট করা।

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):** ধরো, একজন পাহারাদার একটি শান্ত বাগানের দিকে তাকিয়ে আছে। সাধারণ ক্যামেরার মতো বোকা পাহারাদার প্রতি সেকেন্ডে ৩০ বার চিৎকার করে রিপোর্ট দেবে—"গাছটা ওখানেই আছে, দেয়ালটা ওখানেই আছে, বেঞ্চটা ওখানেই আছে!" এতে তার গলা ভেঙে যাবে আর খাতা ভরে যাবে। কিন্তু বুদ্ধিমান পাহারাদার (Event Camera) চুপচাপ বসে থাকবে, আর কেবল তখনই বলবে—"ওই যে, বাম কোণায় একটা বিড়াল নড়ল!" ঠিক এভাবেই মানুষের চোখের রেটিনা আর Neuromorphic Vision কাজ করে—স্থির জিনিস উপেক্ষা করে কেবল পরিবর্তনটুকু মস্তিষ্কে পাঠায়।
* **Mentor / Parent Read-Aloud Script:**
  > "তুমি কি কখনো খেয়াল করেছ, ঘরের দেয়ালের ঘড়িটা এক জায়গায় ঝুলে থাকলে আমাদের চোখ সেদিকে যায় না, কিন্তু হঠাৎ একটা মশা বা পাখি উড়ে গেলে এক মুহূর্তেই আমাদের চোখ সেদিকে ঘুরে যায়? তোমার কী মনে হয়, ড্রোনের ক্যামেরাটাও যদি পুরো ছবি না তুলে শুধু যেটুকু নড়ছে সেটুকু দেখত, তাহলে তার ব্যাটারি কত গুণ বেশি টিকত?"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

1. **মৌলিক নিয়ম ১ (Redundancy Elimination ও Event-Driven Sensing):** বাস্তব পৃথিবীর কোনো দৃশ্যে প্রতি মিলিসেকেন্ডে মাত্র ১% থেকে ৫% পিক্সেলের আলো বদলায়। সাধারণ Frame-Based Camera পুরো $W \times H$ পিক্সেল বারবার পড়ে, কিন্তু Dynamic Vision Sensor (DVS) বা Event Camera প্রতিটি পিক্সেলে স্বাধীনভাবে লগারিদমিক আলোর পরিবর্তন $\Delta \ln(I)$ মাপে। কেবল পরিবর্তন একটি নির্দিষ্ট সীমা (Threshold $C$) পার হলেই `(x, y, t, polarity)` নামের একটি ক্ষুদ্র Event প্যাকেট পাঠায়।
2. **মৌলিক নিয়ম ২ (Precision vs. Efficiency — Quantization):** একটি Neural Network-এ সাধারণত প্রতিটি ওজন (Weight) ৩২-বিট ফ্লোটিং পয়েন্ট (`FP32`) হিসেবে থাকে। কিন্তু Edge ডিভাইসে (যেমন ছোট্ট `ESP` চিপে) `FP32` গুণ করতে প্রচুর RAM ও বিদ্যুৎ লাগে। যদি আমরা `FP32`-কে ৮-বিট ইন্টিজার (`INT8`) বা ৪-বিট (`INT4`)-এ নামিয়ে আনি, তবে মেমরি ৪ থেকে ৮ গুণ কমে যায় এবং গতি ৩–৫ গুণ বাড়ে।
3. **মৌলিক নিয়ম ৩ (Hardware-Aware Compilation):** পাইথনে লেখা AI মডেল সরাসরি `ESP` বা Edge NPU-তে চালানো যায় না। Edge AI Compiler (যেমন TFLite Micro, Apache TVM, বা TensorRT) মডেলের গ্রাফ অপ্টিমাইজ করে—একাধিক স্তর একত্রে জুড়ে দেয় (Operator Fusion), অব্যবহৃত মেমরি পুনর্ব্যবহার করে এবং চিপের SIMD বা Vector Instruction ব্যবহার করে সর্বোচ্চ গতি বের করে।
4. **কারণ ও ফলাফল (Cause & Effect):** ইনপুটে যদি কেবল পরিবর্তনের Event আসে এবং মডেলটি `INT8` Quantization-Aware Training (QAT) দিয়ে তৈরি ও কম্পাইল করা হয়, তবে Latency ৫০ মিলিসেকেন্ড থেকে কমে ১ মিলিসেকেন্ডের নিচে নামে এবং Motion Blur প্রায় শূন্য হয়ে যায়। আর যদি Threshold খুব কম রাখা হয়, তবে সামান্য Noise-এই অসংখ্য ভুয়া Event তৈরি হয়ে সিস্টেম ভারী হয়ে যাবে।

```mermaid
flowchart LR
    A["বাস্তব দৃশ্য (Alo ও গতি)"] --> B["Event Sensor / Frame Diff (কেবল পরিবর্তন শনাক্ত)"]
    B --> C["Sparse Event Stream (x, y, t, polarity)"]
    C --> D["QAT INT8 / SNN মডেল (Edge AI Compiler অপ্টিমাইজড)"]
    D --> E["তাৎক্ষণিক অ্যাকশন (ESP / ড্রোন কন্ট্রোল)"]
    E --> F["ফিডব্যাক লুপ (Threshold ও Exposure সমন্বয়)"]
    F --> B
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

* **Event Camera-র মূল সমীকরণ (Log-Intensity Trigger):**
  প্রতিটি পিক্সেল $(x, y)$-এ সময় $t$-এ আলোর তীব্রতা $I(x, y, t)$ হলে, একটি নতুন Event তৈরি হবে কেবল তখনই যখন শেষ Event-এর সময় $t_{\text{prev}}$ থেকে লগারিদমিক পার্থক্য Threshold $C$-এর সমান বা বেশি হয়:
  $$|\ln I(x, y, t) - \ln I(x, y, t_{\text{prev}})| \ge C$$
  এখানে Polarity $p \in \{+1, -1\}$ নির্দেশ করে আলো বেড়েছে নাকি কমেছে। লগারিদমিক স্কেল ব্যবহারের কারণে Event Camera-র Dynamic Range হয় **120 dB+** (সাধারণ ক্যামেরার ৬০ dB-র তুলনায় বহু গুণ বেশি)—অর্থাৎ তীব্র রোদ আর ঘুটঘুটে ছায়া একসাথেই স্পষ্ট দেখা যায়!

* **Affine Quantization সমীকরণ (FP32 থেকে INT8 রূপান্তর):**
  একটি বাস্তব ফ্লোটিং-পয়েন্ট সংখ্যা $r$-কে ইন্টিজার $q \in [-128, 127]$-এ রূপান্তরের সূত্র:
  $$q = \text{clip}\left(\text{round}\left(\frac{r}{S}\right) + Z,\; q_{\min},\; q_{\max}\right)$$
  যেখানে Scale factor $S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}$ এবং Zero-Point $Z$ হলো শূন্যের ইন্টিজার মান।
  **উদাহরণ:** ধরা যাক কোনো স্তরের ওজন $r \in [-1.0, 1.0]$ এবং আমরা Signed `INT8` ($[-127, 127]$) ব্যবহার করছি। তাহলে $S = \frac{1.0 - (-1.0)}{254} \approx 0.007874$ এবং $Z = 0$। এখন $r = 0.50$ হলে $q = \text{round}(0.50 / 0.007874) = 64$। ডি-কোয়ান্টাইজ করলে $\hat{r} = 64 \times 0.007874 = 0.5039$, অর্থাৎ ত্রুটি মাত্র ০.০০৩৯! Quantization-Aware Training (QAT)-এ ট্রেনিংয়ের সময়ই এই "Fake Quantization" ত্রুটি যোগ করা হয়, যাতে নিউরাল নেটওয়ার্ক নিজেই এই ছোট্ট ত্রুটি মানিয়ে নেওয়া শিখে ফেলে।

* **তুলনামূলক বিশ্লেষণ (Frame Camera বনাম Event Camera ও PTQ বনাম QAT):**

| বৈশিষ্ট্য | সাধারণ Frame Camera (RGB) | Event Camera (DVS / Neuromorphic) |
| :--- | :--- | :--- |
| **আউটপুট ধরন** | নির্দিষ্ট সময় পরপর সম্পূর্ণ ছবি (30–60 FPS) | কেবল পরিবর্তিত পিক্সেলের অ্যাসিঙ্ক্রোনাস Event |
| **Latency (বিলম্ব)** | ১৬–৩৩ মিলিসেকেন্ড | ১০ মাইক্রোসেকেন্ডের কম |
| **Motion Blur** | দ্রুত গতিতে ছবি ঝাপসা হয় | প্রায় শূন্য (Zero Motion Blur) |
| **Dynamic Range** | ~৬০ dB | ১২০–১৪০ dB |
| **বিদ্যুৎ ও ব্যান্ডউইথ** | স্থির দৃশ্যেও সর্বোচ্চ খরচ | স্থির দৃশ্যে প্রায় শূন্য খরচ |

* **কোড / সিমুলেশন (Python-এ Event Camera ও INT8 Quantization সিমুলেটর):**
  নিচের কোডটি দিয়ে সাধারণ দুই ফ্রেম থেকে Event Stream তৈরি এবং `FP32` ওয়েটকে `INT8`-এ রূপান্তর করে ত্রুটি (Quantization Error) মাপা যায়:

```python
import math

def simulate_event_camera(frame_prev, frame_curr, threshold=0.25):
    """লগারিদমিক আলোর পরিবর্তন মেপে Sparse Event Stream তৈরি করে।"""
    events = []
    eps = 1e-3  # শূন্যের লগ এড়াতে ক্ষুদ্র মান
    for y in range(len(frame_curr)):
        for x in range(len(frame_curr[0])):
            delta = math.log(frame_curr[y][x] + eps) - math.log(frame_prev[y][x] + eps)
            if abs(delta) >= threshold:
                polarity = 1 if delta > 0 else -1
                events.append((x, y, polarity, round(delta, 3)))
    return events

def quantize_int8_symmetric(weights):
    """Symmetric INT8 Quantization ও Reconstruction Error হিসাব করে।"""
    max_abs = max(abs(w) for w in weights)
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    q_weights = [max(-127, min(127, round(w / scale))) for w in weights]
    dequantized = [q * scale for q in q_weights]
    mse = sum((w - dw) ** 2 for w, dw in zip(weights, dequantized)) / len(weights)
    return q_weights, scale, mse

# ১. Event Camera টেস্ট (৩x৩ গ্রিডে কেবল মাঝের পিক্সেল বদলেছে)
f1 = [[50, 50, 50], [50, 50, 50], [50, 50, 50]]
f2 = [[50, 51, 50], [50, 120, 50], [49, 50, 50]]
evs = simulate_event_camera(f1, f2, threshold=0.25)
print(f"মোট পিক্সেল: 9, শনাক্তকৃত Event: {len(evs)} -> {evs}")

# ২. INT8 Quantization টেস্ট
fp32_w = [-0.85, -0.12, 0.03, 0.44, 0.92]
q_w, sc, err = quantize_int8_symmetric(fp32_w)
print(f"INT8 Weights: {q_w} | Scale: {sc:.5f} | MSE Error: {err:.8f}")
```

* **Edge Cases ও Failure Modes:**
  1. **স্থির বস্তু অদৃশ্য হয়ে যাওয়া:** Event Camera-র সামনে কোনো বস্তু একদম স্থির থাকলে এবং ক্যামেরাও স্থির থাকলে কোনো Event তৈরি হয় না। সমাধান: Hybrid সেন্সর (APS + DVS) ব্যবহার করা বা ক্যামেরায় ক্ষুদ্র কম্পন (Micro-saccade, যেমন মানুষের চোখে ঘটে) রাখা।
  2. **Outlier Weight Collapse (PTQ ব্যর্থতা):** যদি কোনো স্তরে ৯৯% ওজন `[-0.5, 0.5]`-এর মধ্যে থাকে কিন্তু মাত্র একটি ওজন `50.0` হয়, তবে Scale $S$ বিশাল হয়ে গিয়ে বাকি ৯৯% ওজন শূন্যে চ্যাপ্টা হয়ে যাবে। সমাধান: Per-Channel Quantization ও QAT ব্যবহার করা।
  3. **Memory Fragmentation on ESP:** Edge Compiler-এ Tensor Arena-র সাইজ ঠিকমতো আগে থেকে নির্ধারণ না করলে রানটাইমে `ESP` রিবুট (Panic/Crash) করে।

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | ক্লাউড কোম্পানিগুলো চায় আপনি সব ভিডিও ক্লাউডে পাঠান (মাসিক সাবস্ক্রিপশন আয়), আর হার্ডওয়্যার/ড্রোন নির্মাতারা চায় কম ব্যাটারি ও কম দামের চিপে স্থানীয়ভাবেই (On-Device) কাজ হোক। |
| **Dominant Strategy** | ডেটা সংগ্রহের উৎসেই (Sensor-level) অপ্রয়োজনীয় তথ্য বাদ দিয়ে কেবল Sparse Event ও Quantized `INT8` মডেল চালানো—এতে ইন্টারনেট খরচ, গোপনীয়তা ঝুঁকি এবং ব্যাটারি খরচ সব একসাথে কমে। |
| **Red-Ocean / Exploitation Trap** | "বেশি মেগাপিক্সেল ও দামি ক্লাউড AI" বিজ্ঞাপনে ভুলে গিয়ে সাধারণ ফসল পাহারা বা সিকিউরিটির জন্য ভারী সিস্টেম কেনা, যা লোডশেডিং বা দুর্বল নেটওয়ার্কে অকেজো হয়ে পড়ে। |
| **Second-Order Effects** | কম বিদ্যুতের Neuromorphic ও Edge AI ছড়িয়ে পড়লে গ্রামের সোলার-চালিত কৃষি সেন্সর, স্বয়ংক্রিয় ড্রোন ও মেডিক্যাল ডিভাইস ইন্টারনেট ছাড়াই বছরের পর বছর চলতে পারবে। |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

* **সৃষ্টিতত্ত্ব ও বিনয়:** মানুষের চোখের রেটিনা ও ফড়িংয়ের দৃষ্টিশক্তি কোটি কোটি গুণ বেশি দক্ষ হয়ে তৈরি করা হয়েছে। বিজ্ঞানীরা আজ কোটি ডলার খরচ করে সেই সৃষ্টির ক্ষুদ্র একটি নীতি (Event-Driven Vision) অনুকরণ করার চেষ্টা করছেন। এটি আমাদের অহংকার কমিয়ে স্রষ্টার প্রজ্ঞার প্রতি গভীর বিনয় শেখায়।
* **নৈতিক সীমারেখা (Red Lines):** গোপনে মানুষের ওপর নজরদারি (Mass Surveillance) বা স্বয়ংক্রিয় প্রাণঘাতী অস্ত্রে (Autonomous Weapons) এই অতি-দ্রুত ভিশন ব্যবহার করা অনৈতিক। বরং জীবনরক্ষা, অন্ধ মানুষের সহায়ক চশমা, ফসলের পোকা শনাক্তকরণ ও সড়ক দুর্ঘটনা প্রতিরোধে এর ব্যবহার ন্যায়সঙ্গত।
* **আত্মমূল্যায়ন প্রশ্ন:** আমি যখন একটি স্মার্ট ক্যামেরা বা সেন্সর সিস্টেম ডিজাইন করছি, তখন কি ব্যবহারকারীর প্রাইভেসি রক্ষা করে ডেটা ডিভাইসের ভেতরেই প্রসেস করছি, নাকি অপ্রয়োজনে ব্যক্তিগত ছবি বাইরে সংরক্ষণ করছি?

## ৭. Ultra-Creativity & Cross-Domain Synthesis (জিনিয়াস সংযোগ)

* **Cross-Domain সংযোগ:** Event Camera-র "কেবল পরিবর্তন হলেই সিগন্যাল পাঠানো" নীতিটি আসলে **Part-07 (Interrupt-Driven Embedded Systems)**-এর Hardware Interrupt এবং **Part-13 (Operating Systems)**-এর Event Loop (`epoll`/`io_uring`)-এর হুবহু প্রতিরূপ! Polling বাদ দিয়ে Interrupt-এ গেলে যেমন CPU বাঁচে, Frame বাদ দিয়ে Event-এ গেলে তেমনি Vision সিস্টেমের শক্তি বাঁচে।
* **"What If?" চ্যালেঞ্জ:** কী হবে যদি একটি সাধারণ সস্তা `ESP`-CAM মডিউলে আমরা পূর্ণ রেজোলিউশনের বদলে কেবল আগের ফ্রেম আর বর্তমান ফ্রেমের পার্থক্য (Software Frame-Differencing Event) বের করে একটি ক্ষুদ্র সোলার-চালিত "পোকা ও বন্যপ্রাণী সতর্কতা সেন্সর" বানাই, যা কেবল পাতার নড়াচড়া নয় বরং নির্দিষ্ট গতির প্রাণী দেখলেই জাগ্রত হবে?

## ৮. Build-from-Scratch Challenge (হাতেকলমে প্রমাণ)

1. **Level 0–1 (৳০ হোম এক্সপেরিমেন্ট — মানুষের চোখের Event Sensor পরীক্ষা):**
   একটি শান্ত ঘরে দেয়ালের একটি নির্দিষ্ট বিন্দুর দিকে ৩০ সেকেন্ড একদৃষ্টিতে তাকিয়ে থাকো। লক্ষ করবে, চোখের প্রান্তে (Peripheral Vision) থাকা স্থির আসবাবপত্রগুলো যেন ধীরে ধীরে ঝাপসা বা অদৃশ্য হয়ে যাচ্ছে। এবার ওই বিন্দু থেকে চোখ না সরিয়েই তোমার এক হাতের আঙুল মাথার পাশে নিয়ে সামান্য নাড়াও। দেখবে, আঙুলটা সাথে সাথেই তীক্ষ্ণভাবে ধরা পড়ছে! এটিই প্রমাণ করে মানুষের চোখের প্রান্তীয় রেটিনা মূলত একটি জীবন্ত Event Camera (Magnocellular Pathway)।
2. **Level 2–3 (Builder / Engineer):**
   উপরের Python কোডটি তোমার ল্যাপটপের ওয়েবক্যাম বা দুটি সাধারণ ছবির ওপর চালাও। দুই ফ্রেমের লগারিদমিক পার্থক্য বের করে কেবল সাদা (+1) ও কালো (-1) পিক্সেল দিয়ে একটি "Virtual Event Frame" আঁকো এবং দেখো সাধারণ ছবির তুলনায় কত শতাংশ ডেটা কমে গেছে। এরপর একটি ছোট TensorFlow/PyTorch মডেলকে `INT8` TFLite-এ রূপান্তর করে ফাইলের সাইজ তুলনা করো।
3. **PhD+ (Research & Invention):**
   একটি `ESP` মাইক্রোকন্ট্রোলারে Software Event-Diffing + `INT8` Depthwise Separable CNN পাইপলাইন ডিজাইন করে মেমরি ব্যান্ডউইথ, SRAM Tensor Arena ব্যবহার এবং প্রতি ইনফারেন্সে শক্তি খরচ (mJ/inference) পরিমাপ করে একটি বেঞ্চমার্ক রিপোর্ট তৈরি করো।

## ৯. নিজেকে যাচাই করার প্রশ্ন (Self-Check Questions)

1. সাধারণ 30 FPS ক্যামেরার তুলনায় Event Camera কেন দ্রুতগামী ড্রোনে Motion Blur ছাড়াই কাজ করতে পারে?
2. Post-Training Quantization (PTQ)-এর চেয়ে Quantization-Aware Training (QAT) কখন এবং কেন ভালো ফলাফল দেয়?
3. একটি Edge AI Compiler কীভাবে একই মডেলের সাইজ না কমিয়েও তার চালানোর গতি (Inference Speed) বাড়িয়ে দেয়?

## ১০. Mastery Checklist ও নেভিগেশন

- [ ] `Feynman Test` পাস করেছি (৫ বছরের শিশুকে পাহারাদারের গল্প দিয়ে Event Camera বোঝাতে পারি)।
- [ ] `First Principles` (Log-Intensity Trigger, Affine Quantization) ও `Failure Mode` বুঝেছি।
- [ ] `Game Theory` ও নৈতিক সীমারেখা বিশ্লেষণ করেছি।
- [ ] **৳০ হোম এক্সপেরিমেন্ট** বা Python সিমুলেশন সম্পন্ন করেছি।

| পূর্ববর্তী অধ্যায় | মূল সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 11: Edge VLM, VLA ও Neural Audio](../11-multimodal-edge-ai-vla-and-neural-audio/lesson-11-vla-models-edge-vlm-neural-audio-and-low-power-esp-ai.md) | [Part-00-Master-Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | Lesson 13 (আসছে) |
