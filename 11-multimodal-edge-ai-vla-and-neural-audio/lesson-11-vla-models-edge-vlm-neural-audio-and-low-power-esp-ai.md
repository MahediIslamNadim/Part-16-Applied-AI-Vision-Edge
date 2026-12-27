# Lesson 11: Edge VLM, Vision-Language-Action (VLA) ও Neural Audio — রোবট ও ESP ডিভাইস কীভাবে দেখে, শুনে ও বুঝে নিজেই কাজ করে?

> **এক লাইনের মূল কথা:** এই অধ্যায়টি শেষ করলে তুমি বুঝতে পারবে কীভাবে ছোট ডিভাইসে **Edge VLM (Vision-Language Model)** ছবি দেখে বাংলায় বা ইংরেজিতে ব্যাখ্যা দেয়, কীভাবে **VLA (Vision-Language-Action)** মডেল মানুষের কথা শুনে রোবটের মোটর চালায়, এবং কীভাবে **Neural Audio** ও **Two-Tier Edge Architecture** (**ESP** + লোকাল এজ নোড) ব্যবহার করে কম বিদ্যুৎ ও কম খরচে বুদ্ধিমান বাস্তব সিস্টেম তৈরি করা যায়।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-16-Applied-AI-Vision-Edge` |
| **Difficulty Tier** | `Level 0: Kids -> Level 3: Engineer / PhD+ (Long-Form Edition)` |
| **আনুমানিক সময়** | `৬৫ মিনিট পড়া + ৯০ মিনিট Build Challenge` |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 03: Edge AI ও TinyML (ESP)](../03-edge-ai-and-tinyml/lesson-03-edge-ai-tinyml-running-ai-on-esp-without-internet.md), [Lesson 07: YOLO ও Edge Vision](../07-realtime-vision-and-edge-deployment/lesson-07-yolo-pose-estimation-and-realtime-edge-vision-pipelines.md), [Lesson 10: Field Edge AI](../10-field-deployment-vslam-and-federated-edge/lesson-10-visual-slam-federated-learning-and-field-ready-esp-edge-ai.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-07-PCB-and-Embedded`, `Part-10-Robotics-Mechanics-Control`, `Part-15-AI-Math-and-Deep-Learning` |
| **Audio / Visual লিংক** | [Lesson 11 অডিও স্ক্রিপ্ট](lesson-11-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** সাধারণ **YOLO** বা **Object Detection** মডেল শুধু নির্দিষ্ট কিছু লেবেল (যেমন "পাতা", "পোকা", "মানুষ") চিনতে পারে—তাকে যদি বলো "যে পাকা টমেটোটা পাতার আড়ালে অর্ধেক ঢাকা আছে সেটা আলতো করে তুলে ঝুড়িতে রাখো", তবে পুরনো **CV** সিস্টেম কিছুই বুঝবে না! কিন্তু নতুন প্রজন্মের **VLM** ও **VLA (Vision-Language-Action)** মডেল সরাসরি ক্যামেরার ছবি দেখে, মানুষের সাধারণ ভাষার নির্দেশ শোনে, এবং নিজেই রোবটের হাতের মোটরের কোণ (**Action Tokens**) বের করে কাজটি করে ফেলে! আর মজার ব্যাপার হলো, একটি মাত্র ৫ ডলারের **ESP** ডিভাইসও **Two-Tier Edge Architecture**-এর মাধ্যমে এই শক্তির সাথে যুক্ত হয়ে ২৪/৭ কাজ করতে পারে—কীভাবে?
* **প্রচলিত ভুল ধারণা (Common Myth):** অনেকেই ভাবেন বড় **VLM** বা **VLA** চালাতে বুঝি সবসময় বিশাল ক্লাউড সার্ভার আর হাই-স্পিড ইন্টারনেট লাগে, অথবা ছোট **ESP** চিপে বুঝি কোনো স্মার্ট ভিশন-অডিও সিস্টেম বানানো সম্ভব নয়। আসলে **INT4 Quantization**-এর কারণে ২–৪ বিলিয়ন প্যারামিটারের **Edge VLM** এখন একটি সাধারণ ল্যাপটপ, **Raspberry Pi 5**, বা **Jetson Orin Nano**-তেই অফলাইনে চলে—আর **ESP** চিপটি অতি কম বিদ্যুতে (মিলিওয়াটে) **Wake-Word** বা **Motion Trigger** হিসেবে পাহারা দিয়ে কেবল দরকারি মুহূর্তেই বড় এজ নোডটিকে জাগিয়ে দেয়!

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):** ধরো তোমার খামারে দুজন সহকারী আছে। প্রথম সহকারী হলো **ESP** (ছোট পাহারাদার)—সে সারা দিন-রাত মাত্র এক কাপ চা খেয়েই (অতি কম ব্যাটারি) জেগে থাকে এবং শুধু দেখে ও শোনে: "কোনো পাখি ঢুকল কি?", "পাম্পের মোটরে অদ্ভুত শব্দ হচ্ছে কি?" কোনো অদ্ভুত কিছু দেখলেই সে সাথে সাথে দ্বিতীয় সহকারীকে (**Edge VLM / VLA** — বড় বিশেষজ্ঞ) ডেকে তোলে! বিশেষজ্ঞ এসে ক্যামেরা দিয়ে পুরো পরিস্থিতি দেখে, তোমার বাংলা কথা শুনে বুঝে ফেলে কী করতে হবে, আর রোবটের হাত দিয়ে কাজটি সমাধান করে আবার ঘুমিয়ে পড়ে! এতে বিদ্যুৎও বাঁচে, ইন্টারনেটও লাগে না, আবার মানুষের মতো বুদ্ধিমত্তাও পাওয়া যায়!
* **Mentor / Parent Read-Aloud Script:**
  > "তুমি কি কখনো খেয়াল করেছ তোমার চোখ কোনো জিনিস দেখলে আর কান কোনো কথা শুনলে হাত সাথে সাথে কাজ শুরু করে দেয়? চোখ, কান আর হাতকে একসাথে জুড়ে দেওয়ার এই এআই প্রযুক্তিকেই বলে ভিশন-ল্যাঙ্গুয়েজ-অ্যাকশন! ভাবো তো, বাড়ির ছোট পাহারাদার আর বড় বিশেষজ্ঞ মিলে কাজ করলে বিদ্যুৎ কতটা বাঁচবে?"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

আধুনিক **Multimodal Edge AI** তিনটি মূল প্রযুক্তির সমন্বয়ে কাজ করে:

1. **মৌলিক নিয়ম ১ (Edge VLM — ছবি ও ভাষার সেতুবন্ধন):** একটি **VLM**-এ তিনটি অংশ থাকে: (ক) **Vision Encoder** (যেমন SigLIP/ViT) যা ছবিকে ভেক্টর টোকেনে বদলায়, (খ) **Projector** যা ভিশন টোকেনকে ভাষার টোকেনের একই ভাষায় অনুবাদ করে, এবং (গ) ছোট **Quantized LLM** (যেমন 1B–3B INT4) যা ছবি ও প্রশ্ন একসাথে বুঝে উত্তর দেয়।
2. **মৌলিক নিয়ম ২ (VLA — Vision-Language-Action):** **VLM**-এর আউটপুট হলো সাধারণ কথা (Text), কিন্তু **VLA** (যেমন OpenVLA বা RT-2) টেক্সট বলার বদলে সরাসরি রোবটের ৭-ডাইমেনশন অ্যাকশন (`dx, dy, dz, roll, pitch, yaw, gripper`) সংখ্যায় (**Action Tokens**) আউটপুট দেয়! ফলে প্রতিটি নতুন কাজের জন্য আলাদা প্রোগ্রাম না লিখেই রোবটকে শুধু কথায় বলে নতুন কাজ করানো যায়।
3. **মৌলিক নিয়ম ৩ (Neural Audio ও On-Device Voice):** পুরনো ভয়েস সিস্টেম ছিল তিন টুকরো (Speech-to-Text -> LLM -> Text-to-Speech), যাতে অনেক দেরি (**Latency**) হতো। আধুনিক **Neural Audio** (যেমন **Mel-Spectrogram + Whisper Tiny / Moonshine** এবং **Neural Audio Codecs**) সরাসরি শব্দের তরঙ্গ বুঝে মিলিসেকেন্ডের মধ্যে সাড়া দেয়, এমনকি আশপাশের বাতাস বা ইঞ্জিনের কোলাহল (**Noise Suppression**) বাদ দিয়েও!
4. **মৌলিক নিয়ম ৪ (Two-Tier Cascade Architecture — ESP + Edge Node):** একটি **Jetson/Pi** সারাক্ষণ চালু থাকলে ১০–১৫ ওয়াট বিদ্যুৎ খায়, যা ছোট সোলার প্যানেলে চালানো কঠিন। কিন্তু একটি **ESP** মাত্র $0.05\text{ W}$–$0.2\text{ W}$-এ **TinyML** দিয়ে ২৪ ঘণ্টা পাহারা দিয়ে কেবল ইভেন্ট ঘটলেই (দিনে হয়তো মোট ৩০ মিনিট) বড় **Edge VLM** নোডকে জাগিয়ে দিলে গড় বিদ্যুৎ খরচ ৯০%-এরও বেশি কমে যায়!

```mermaid
flowchart LR
    A["ESP + Camera / Mic (অতি কম বিদ্যুৎ TinyML পাহারাদার)"] --> B{"কোনো ইভেন্ট বা Wake-Word?"}
    B -- "না" --> C["Deep Sleep / Low Power (0.1W)"]
    B -- "হ্যাঁ" --> D["Local Edge Node (INT4 VLM / VLA / Whisper)"]
    D --> E["অ্যাকশন বা বাংলা সতর্কবার্তা (Robot Arm / Relay / Alert)"]
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

### ক. Two-Tier Edge AI পাওয়ার বাজেট ও ব্যাটারি সাশ্রয়ের সমীকরণ

ধরো **Always-On** বড় এজ নোডের ক্ষমতা $P_{\text{edge}}$, **ESP** পাহারাদারের ক্ষমতা $P_{\text{esp}}$, এবং দিনের কত অংশ সময় ($d \in [0, 1]$, **Duty Cycle**) আসল ইভেন্ট ঘটে বড় নোড চালু থাকে। তাহলে গড় বিদ্যুৎ খরচ:

$$P_{\text{avg}} = P_{\text{esp}} + d \cdot P_{\text{edge}}$$

**গাণিতিক উদাহরণ:** ধরো একটি **Jetson Orin Nano** ($P_{\text{edge}} = 10\text{ W}$) খামারে ২৪ ঘণ্টা চালু থাকলে দিনে খরচ হবে $10 \times 24 = 240\text{ Wh}$। কিন্তু যদি একটি **ESP** ($P_{\text{esp}} = 0.2\text{ W}$) পাহারা দিয়ে দিনে মাত্র ১.২ ঘণ্টা ($d = 1.2/24 = 0.05$) বড় নোডটিকে জাগায়:

$$P_{\text{avg}} = 0.2 + 0.05 \times 10 = 0.2 + 0.5 = 0.7\text{ W} \implies \text{দৈনিক খরচ } = 0.7 \times 24 = 16.8\text{ Wh}$$

অর্থাৎ বিদ্যুৎ খরচ $240\text{ Wh}$ থেকে নেমে এলো মাত্র **$16.8\text{ Wh}$**—প্রায় **৯৩% বিদ্যুৎ সাশ্রয়**! ফলে বিশাল সোলার প্যানেলের বদলে একটি ছোট ২০ ওয়াট সোলার প্যানেলেই পুরো স্মার্ট এআই স্টেশন চলবে!

### খ. INT4 Quantization-এ মেমোরি সাশ্রয়

একটি $3\text{B}$ (৩ বিলিয়ন) প্যারামিটারের **Edge VLM** যদি **FP16** (২ বাইট/প্যারামিটার)-এ রাখা হয় তবে লাগে $6\text{ GB}$ **RAM**, কিন্তু **INT4** (০.৫ বাইট/প্যারামিটার)-এ রাখলে লাগে মাত্র $\approx 1.5\text{ GB} + \text{KV Cache}$ (~$2.2\text{ GB}$)—যা সাধারণ ৮ জিবি র‍্যামের মিনি পিসি বা **Raspberry Pi 5**-এ অনায়াসে চলে!

### গ. Edge AI আর্কিটেকচারের তুলনামূলক ছক

| স্তর / মডেল | হার্ডওয়্যার | বিদ্যুৎ খরচ | ল্যাটেন্সি | মূল ক্ষমতা |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0: TinyML (INT8)** | **ESP** / Cortex-M | 0.05 – 0.3 W | 5 – 30 ms | Wake-word, মোশন, মোটর ভাইব্রেশন অ্যানোমালি |
| **Tier 1: Edge CV (YOLO-Nano)** | Pi 5 / Coral / Hailo NPU | 3 – 7 W | 10 – 40 ms | রিয়েল-টাইম অবজেক্ট ট্র্যাকিং, কাউন্টিং |
| **Tier 2: Edge VLM (2B–4B INT4)** | Jetson Orin / Mini PC | 7 – 15 W | 0.3 – 1.5 s | জটিল দৃশ্য বোঝা, ফসলের রোগের বর্ণনা, বাংলা রিপোর্ট |
| **Tier 3: VLA (Robot Policy)** | Jetson Orin AGX / GPU | 15 – 40 W | 50 – 200 ms (5–20 Hz) | কথা ও ছবি বুঝে সরাসরি রোবট হাতের কন্ট্রোল |

### ঘ. Python কোড: Two-Tier ESP + Edge VLM পাওয়ার বাজেট ও VLA Action De-Tokenizer

```python
def power_budget_comparison(p_esp_w, p_edge_w, active_hours_per_day):
    always_on_wh = p_edge_w * 24.0
    duty = active_hours_per_day / 24.0
    two_tier_avg_w = p_esp_w + duty * p_edge_w
    two_tier_wh = two_tier_avg_w * 24.0
    saving_pct = (1.0 - two_tier_wh / always_on_wh) * 100.0
    return always_on_wh, two_tier_wh, saving_pct

def detokenize_vla_action(token_id, min_val=-1.0, max_val=1.0, bins=256):
    # VLA মডেল 0..255 টোকেনকে বাস্তব রোবট অ্যাকশন (-1.0 থেকে +1.0) এ রূপান্তর করে
    clamped = max(0, min(bins - 1, token_id))
    return min_val + (clamped / (bins - 1)) * (max_val - min_val)

on_wh, cascade_wh, pct = power_budget_comparison(p_esp_w=0.2, p_edge_w=10.0, active_hours_per_day=1.2)
print(f"Always-On Edge : {on_wh:.1f} Wh/day")
print(f"ESP + Edge VLM : {cascade_wh:.1f} Wh/day (সাশ্রয়: {pct:.1f}%)")

# VLA Action টোকেন থেকে রোবটের dx, dy, gripper মান বের করা
action_tokens = [192, 128, 255]
actions = [round(detokenize_vla_action(tok), 2) for tok in action_tokens]
print(f"VLA Tokens {action_tokens} -> Robot Actions (dx, dy, gripper): {actions}")
```

### ঙ. Edge Cases ও Failure Modes (বাস্তব ইঞ্জিনিয়ারিংয়ের বিপদ)

1. **VLA Action Latency ও Safety Envelope:** একটি **VLA** মডেল যদি প্রতি সেকেন্ডে মাত্র ৫ বার (5 Hz) অ্যাকশন দেয়, তবে দ্রুত নড়তে থাকা বস্তু ধরতে গিয়ে রোবট ধাক্কা খেতে পারে। তাই **VLA**-কে হাই-লেভেল প্ল্যানার হিসেবে রেখে নিচে ২০০ Hz-এর হার্ডওয়্যার **Safety Limit** ও **PID/MPC** কন্ট্রোলার রাখা বাধ্যতামূলক।
2. **VLM Hallucination in Low Light:** কুয়াশা বা রাতের ঝাপসা ক্যামেরা ফ্রেমে ছোট **Edge VLM** কখনো কখনো এমন বস্তু বর্ণনা করে ফেলে যা ছবিতে নেই! তাই গুরুত্বপূর্ণ অ্যালার্মের আগে অন্তত ২–৩টি ধারাবাহিক ফ্রেম যাচাই (**Temporal Confirmation**) করতে হয়।
3. **Thermal Throttling in Sealed Enclosures:** মাঠে রোদের মধ্যে ওয়াটারপ্রুফ বক্সে **Edge VLM** চালালে চিপ গরম হয়ে গতি অর্ধেক হয়ে যেতে পারে (Part 08, Lesson 11-এর **Thermal Management** এখানে সরাসরি কাজে লাগে)।

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | ক্লাউড এআই কোম্পানিগুলো চায় প্রতিটি ক্যামেরার ছবি তাদের সার্ভারে যাক (মাসিক এপিআই বিল), কিন্তু কৃষক, কারখানা ও বাড়ির মালিক চান **Zero Monthly Fee** এবং ১০০% লোকাল প্রাইভেসি। |
| **Dominant Strategy** | **ESP (TinyML)** + **Local Quantized Edge VLM** কম্বিনেশন হলো বাংলাদেশের গ্রামীণ কৃষি, স্মার্ট শপ ও অফলাইন শিক্ষার জন্য সবচেয়ে সাশ্রয়ী ও টেকসই আর্কিটেকচার। |
| **Red-Ocean / Exploitation Trap** | সাধারণ একটি মোশন বা টেম্পারেচার থ্রেশহোল্ডের কাজের জন্য অকারণে ১০ ওয়াটের **VLM** ব্যবহার করা সম্পদের অপচয়—যেখানে সহজ লজিক কাজ করে, সেখানে এআই ঢোকানো উচিত নয়। |
| **Second-Order Effects** | অফলাইন **Neural Audio + Edge VLM** সহজলভ্য হলে বাংলাদেশের নিরক্ষর কৃষক বা বয়স্ক মানুষও ইংরেজি না জেনেই নিজের ভাষায় কথা বলে ও ছবি দেখিয়ে তাৎক্ষণিক কৃষি বা কারিগরি সাহায্য নিতে পারবেন! |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

* **সৃষ্টিতত্ত্ব ও বিনয়:** একজন সাধারণ মানুষ একই মুহূর্তে চোখ দিয়ে দেখে, কান দিয়ে শোনে, আর হাত দিয়ে সূক্ষ্ম কাজ করে মাত্র ২০ ওয়াট জৈব শক্তিতে! আমাদের তৈরি সবচেয়ে উন্নত **VLA** রোবটও এখনো সেই দক্ষতার ধারেকাছে পৌঁছাতে পারেনি—এই সত্য আমাদের সৃষ্টিকর্তার নিপুণ সৃষ্টির সামনে বিনয়ী করে।
* **নৈতিক সীমারেখা (Red Lines):** বাড়ি, দোকান বা মাঠে **Edge VLM** ও **Neural Audio** ক্যামেরা-মাইক্রোফোন বসালে কখনোই মানুষের অনুমতি ছাড়া ব্যক্তিগত কথোপকথন বা ভিডিও রেকর্ড করে বাইরে পাঠানো যাবে না; সব ডেটা ডিভাইসেই প্রসেস করে সাথে সাথে মুছে ফেলা (**Privacy-by-Design**) নৈতিক দায়িত্ব।
* **আত্মমূল্যায়ন প্রশ্ন:** আমি যে স্মার্ট ভিশন বা অডিও ডিভাইসটি ডিজাইন করছি, সেটি কি আমার নিজের বাড়িতে আমার পরিবারের সামনেও আমি ১০০% নিশ্চিন্তে ও নিরাপদ ভেবে বসাতে পারব?

## ৭. Ultra-Creativity & Cross-Domain Synthesis (জিনিয়াস সংযোগ)

* **Cross-Domain সংযোগ:** **ESP + Edge VLM**-এর **Two-Tier Cascade** হলো মানুষের স্নায়ুতন্ত্রের **Spinal Reflex + Prefrontal Cortex**-এর মতো! গরম কিছু ছুঁলে মেরুদণ্ড (ESP) মিলিসেকেন্ডে হাত সরিয়ে নেয়, আর জটিল সিদ্ধান্তের সময় মস্তিষ্কের বড় অংশ (Edge VLM) কাজ করে।
* **"What If?" চ্যালেঞ্জ:** একটি মোবাইল রিপেয়ার শপে একটি **ESP** ট্রিগার, একটি মাইক্রোস্কোপ ক্যামেরা এবং একটি অফলাইন **Edge VLM** যুক্ত করে কীভাবে এমন একটি "স্মার্ট বেঞ্চ অ্যাসিস্ট্যান্ট" বানানো যায়, যা মাদারবোর্ডের পুড়ে যাওয়া কম্পোনেন্টের ছবি দেখেই বাংলায় বলে দেবে কোন আইসি বা ক্যাপাসিটরটি প্রথমে ডায়োড মোডে চেক করতে হবে?

## ৮. Build-from-Scratch Challenge (হাতেকলমে প্রমাণ)

1. **Level 0–1 (৳০ হোম এক্সপেরিমেন্ট ও Feynman Test):** পরিবারের একজন সদস্যকে তোমার "রোবট হাত" বানাও এবং তুমি হও "VLA ব্রেইন"। তার চোখ বেঁধে দাও (কিন্তু তুমি সব দেখতে পাচ্ছ)। এবার তাকে শুধু সাধারণ বাংলা কথায় নির্দেশ দিয়ে ("হাত ১০ সেমি ডানে নাও, আস্তে নিচে নামাও, গ্লাস ধরো") টেবিল থেকে একটি প্লাস্টিকের গ্লাস তুলতে বলো। দেখবে স্পষ্ট ভাষা আর ফিডব্যাক ছাড়া হাত কীভাবে ভুল করে—এভাবেই ৫ বছরের শিশুকে **Vision-Language-Action** বুঝিয়ে দাও!
2. **Level 2–3 (Builder / Engineer):** উপরের Python কোডটি চালিয়ে তোমার নিজের একটি সোলার প্রজেক্টের জন্য **Two-Tier Power Budget** হিসাব করো। পাশাপাশি নিজের পিসিতে **Ollama** দিয়ে একটি ছোট **Edge VLM** (যেমন 2B–4B মডেল) অফলাইনে চালিয়ে একটি গাছের পাতার বা সার্কিট বোর্ডের ছবি দিয়ে তার বর্ণনা পরীক্ষা করো।
3. **PhD+ (Research & Invention):** **OpenVLA: An Open-Source Vision-Language-Action Model** পেপারটি পড়ো এবং বিশ্লেষণ করো কীভাবে অ্যাকশন-চ্যাংকিং (**Action Chunking**) ব্যবহার করে একটি কম-ফ্রিকোয়েন্সি **VLA** মডেল দিয়েও মসৃণ রোবট মুভমেন্ট পাওয়া যায়।

## ৯. নিজেকে যাচাই করার প্রশ্ন (Self-Check Questions)

1. সাধারণ **Object Detection (YOLO)**, **VLM**, এবং **VLA**-এর মধ্যে মূল পার্থক্য কী?
2. **Two-Tier Edge Architecture** (**ESP** + **Edge VLM**) কীভাবে সোলার পাওয়ার্ড সিস্টেমে ৯০%-এরও বেশি বিদ্যুৎ সাশ্রয় করে?
3. একটি ৩ বিলিয়ন প্যারামিটারের **Edge VLM**-কে **FP16** থেকে **INT4 Quantization** করলে মেমোরি চাহিদা প্রায় কত গুণ কমে যায়?
4. **VLA** রোবট সিস্টেমে হাই-লেভেল মডেলের নিচে লো-লেভেল হার্ডওয়্যার **Safety Limit** থাকা কেন বাধ্যতামূলক?

## ১০. Mastery Checklist ও নেভিগেশন

- [ ] `Feynman Test` পাস করেছি (পাহারাদার **ESP** ও বিশেষজ্ঞ **Edge VLM**-এর গল্প দিয়ে **Two-Tier Edge AI** বোঝাতে পারি)।
- [ ] **VLM** বনাম **VLA**, **Action Tokenization**, এবং **Power Budget** ($P_{\text{esp}} + d \cdot P_{\text{edge}}$) নিজে হিসাব করতে পারি।
- [ ] **Privacy-by-Design**, **Hallucination Check**, এবং **Safety Envelope** বুঝেছি।
- [ ] **৳০ হোম এক্সপেরিমেন্ট** সম্পন্ন করেছি।

| পূর্ববর্তী অধ্যায় | মূল সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 10: Visual SLAM, Federated Learning ও Field Edge AI](../10-field-deployment-vslam-and-federated-edge/lesson-10-visual-slam-federated-learning-and-field-ready-esp-edge-ai.md) | [Part-00-Master-Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | `Lesson 12 (আসছে)` |
