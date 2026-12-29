# Lesson 18: Industrial Visual Anomaly Detection (Autoencoders, PatchCore ও Zero-Defect Quality Control) — মাত্র ৫০টি ভালো ছবি দেখেই ক্যামেরা কীভাবে অচেনা ত্রুটি ধরে ফেলে?

> **এক লাইনের মূল কথা:** হাজার হাজার ভাঙা বা ত্রুটিপূর্ণ ছবির ডেটাসেট ছাড়াই কেবল 'সুস্থ ও ভালো' (Normal) পণ্যের ছবি শিখে নিয়ে Unsupervised Anomaly Detection, Autoencoder Reconstruction Error এবং PatchCore Memory Bank ব্যবহার করে কারখানা বা খামারের যেকোনো অজানা ত্রুটি (Zero-Defect QC) নির্ভুলভাবে শনাক্ত করার ক্ষমতা অর্জন করবে।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-16-Applied-AI-Vision-Edge` |
| **Difficulty Tier** | `Level 0: Kids -> Level 3: Engineer / PhD+` |
| **আনুমানিক সময়** | ৪৫ মিনিট পড়া + ৬০ মিনিট Build Challenge |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 17: Multi-Object Tracking (Kalman, SORT ও ByteTrack)](../17-multi-object-tracking-kalman-sort-and-bytetrack/lesson-17-multi-object-tracking-kalman-sort-and-bytetrack.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-15-AI-Math-and-Deep-Learning`, `Part-06-Electronics-Fundamentals`, `Part-05-Game-Theory-and-World` |
| **Audio / Visual লিংক** | [প্লেইন-টেক্সট বাংলা অডিও স্ক্রিপ্ট](./lesson-18-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** ধরো তুমি একটি স্মার্ট মোবাইল PCB বা বোতল তৈরির কারখানায় Quality Control (QC) ক্যামেরা বসাচ্ছ। কারখানায় দিনে ১ লাখ ভালো প্রোডাক্ট তৈরি হয়, কিন্তু ত্রুটিপূর্ণ (Defective) প্রোডাক্ট হয়তো মাসে মাত্র ৩টি পাওয়া যায় — আর একেকটির ত্রুটি একেক রকম (একটিতে মাইক্রো-ফাটল, একটিতে সোল্ডার ব্রিজ, আরেকটিতে স্ক্র্যাচ)। সাধারণ YOLO বা Object Detection মডেল বানাতে গেলে প্রতিটি ত্রুটির শত শত ছবি লাগে। তাহলে যে ত্রুটি আগে কখনো চোখেই দেখোনি, সেই অচেনা ত্রুটি ক্যামেরা কীভাবে এক সেকেন্ডে ধরে ফেলবে?
* **প্রচলিত ভুল ধারণা (Common Myth):** বেশিরভাগ নতুন AI ইঞ্জিনিয়ার ভাবেন, "ত্রুটি ধরতে হলে মডেলকে হাজার হাজার খারাপ জিনিসের ছবি দিয়ে ট্রেন করতে হবে।" বাস্তবে ইন্ডাস্ট্রিয়াল AI-তে এটি প্রায় অসম্ভব, কারণ ভাঙার ধরন অসীম (Infinite failure modes), কিন্তু 'ভালো' হওয়ার ধরন সীমিত!

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):** একজন অভিজ্ঞ ব্যাংক ক্যাশিয়ারকে জাল নোট চেনার জন্য দুনিয়ার সব রকমের জাল নোট মুখস্থ করতে হয় না। তিনি প্রতিদিন শুধু **আসল নোট** ধরতে ধরতে আসল নোটের কাগজ, জলছাপ আর রঙের প্রতিটি সূক্ষ্ম বৈশিষ্ট্য মগজে গেঁথে ফেলেন। এরপর যখনই হাতে এমন কোনো নোট আসে যেটা আসল নোটের সেই চেনা ছাঁচের সাথে মেলে না — তার মস্তিষ্ক সাথে সাথে লাল বাতি জ্বালিয়ে দেয়: "এটা আসল নয়!" Industrial Visual Anomaly Detection ঠিক এই বুদ্ধিটাই ব্যবহার করে।
* **Mentor / Parent Read-Aloud Script:**
  > "তুমি কি কখনো খেয়াল করেছ, তোমার প্রিয় খেলনা গাড়িতে ছোট্ট একটা দাগ বা চাকা বাঁকা হলেই তুমি সাথে সাথে ধরে ফেলো? কেউ কিন্তু তোমাকে আগে থেকে বলেনি চাকা কীভাবে বাঁকা হতে পারে! শুধু ভালো গাড়িটা কেমন দেখতে, তা জানলেই তুমি যেকোনো নতুন গণ্ডগোল ধরে ফেলতে পারো। আজ আমরা ক্যামেরাকে ঠিক এই জাদুটাই শেখাব।"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

1. **মৌলিক নিয়ম ১ (Normal Manifold Hypothesis):** কোনো নিখুঁত পণ্যের সব ভালো ছবির ফিচার (Feature Vectors) গাণিতিক জায়গায় (Latent Space) একটি ছোট, ঘন ক্লাস্টার বা 'ভালো অঞ্চলের' (Normal Manifold) ভেতর অবস্থান করে। যেকোনো ত্রুটিপূর্ণ ছবি — তা যত অচেনাই হোক — এই ঘন অঞ্চলের বাইরে ছিটকে পড়ে।
2. **মৌলিক নিয়ম ২ (Patch-Level Feature Extraction):** পুরো ছবি একসাথে তুলনা করলে ছোট একটা ফাটল (যেমন ২×২ পিক্সেল) হারিয়ে যায়। তাই আধুনিক **PatchCore** অ্যালগরিদম ছবিকে অসংখ্য ছোট ছোট টুকরো বা **Patch**-এ ভাগ করে, একটি প্রি-ট্রেইনড CNN (যেমন WideResNet) দিয়ে প্রতিটি টুকরোর ফিচার বের করে একটি **Memory Bank**-এ জমিয়ে রাখে।
3. **কারণ ও ফলাফল (Cause & Effect):** পরীক্ষার সময় নতুন পণ্যের প্রতিটি Patch-এর সাথে Memory Bank-এর সবচেয়ে কাছের 'ভালো' Patch-এর দূরত্ব (Nearest-Neighbor Distance) মাপা হয়। দূরত্ব খুব কম হলে পণ্যটি **OK**, আর দূরত্ব থ্রেশহোল্ড ছাড়িয়ে গেলেই শুধু ত্রুটি ধরা পড়ে না — কোন পিক্সেলে ত্রুটি আছে তার একটি **Anomaly Heatmap**-ও তৈরি হয়ে যায়!

```mermaid
flowchart LR
    A["ভালো পণ্যের ৫০টি ছবি (Normal Only)"] --> B["Pre-trained Backbone (Feature Extractor)"]
    B --> C["Patch Embeddings ও Coreset Subsampling"]
    C --> D["Normal Memory Bank (ভালো ফিচারের ভান্ডার)"]
    E["নতুন টেস্ট ছবি (Factory Camera)"] --> B2["একই Backbone দিয়ে Patch Extraction"]
    B2 --> F["k-NN দূরত্ব গণনা (Distance to Memory Bank)"]
    D --> F
    F --> G{"Score > Threshold?"}
    G -- "না (দূরত্ব কম)" --> H["PASS: ত্রুটিহীন পণ্য"]
    G -- "হ্যাঁ (দূরত্ব বেশি)" --> I["FAIL: Anomaly + Defect Heatmap"]
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

* **মূল সমীকরণ / সূত্র:**
  ১. **Autoencoder Reconstruction Error:** ইনপুট ছবি $x$-কে এনকোডার $E$ ছোট ভেক্টরে চেপে ডিকোডার $D$ দিয়ে পুনর্গঠন করলে ত্রুটি স্কোর হয়:
  $$\mathcal{L}_{\text{rec}}(x) = \| x - D(E(x)) \|_2^2$$
  যেহেতু মডেল শুধু ভালো ছবি আঁকতে শিখেছে, ফাটল বা স্ক্র্যাচ দেখলে সে ওটা সঠিকভাবে আঁকতে পারে না — ফলে Reconstruction Error বেড়ে যায়।

  ২. **PatchCore Nearest-Neighbor Anomaly Score:** টেস্ট ছবির প্রতিটি প্যাচ ফিচার $m_{\text{test}} \in \mathcal{P}(x_{\text{test}})$ এবং Coreset Memory Bank $\mathcal{M}_C$-এর মধ্যে সর্বোচ্চ ন্যূনতম ইউক্লিডীয় দূরত্বই (Max of Min Distances) হলো ছবির চূড়ান্ত Anomaly Score:
  $$s^*(x_{\text{test}}) = \max_{m_{\text{test}} \in \mathcal{P}(x_{\text{test}})} \; \min_{m \in \mathcal{M}_C} \| m_{\text{test}} - m \|_2$$

* **পদ্ধতির তুলনামূলক টেবিল:**

| পদ্ধতি | ট্রেনিং ডেটা | ক্ষুদ্র ফাটল ধরার ক্ষমতা | Edge / ESP উপযোগিতা | প্রধান সীমাবদ্ধতা |
| :--- | :--- | :--- | :--- | :--- |
| **Supervised YOLO** | হাজারো ত্রুটির লেবেলড ছবি | মাঝারি (অচেনা ত্রুটি মিস করে) | মাঝারি (NPU প্রয়োজন) | নতুন ধরনের ত্রুটি চিনতে পারে না |
| **Convolutional Autoencoder** | শুধু ভালো (Normal) ছবি | মাঝারি (ব্লারি রিকনস্ট্রাকশন) | ভালো (ছোট মডেল) | অনেক সময় ত্রুটিও হুবহু এঁকে ফেলে |
| **PatchCore (Memory Bank)** | মাত্র ৫০–১০০টি ভালো ছবি | অত্যন্ত উচ্চ (>৯৯% AUROC) | ভালো (Coreset ছোট করলে) | Memory Bank বড় হলে সার্চ স্লো হয় |

* **কোড / হার্ডওয়্যার / সিস্টেম ডিজাইন (যাচাইকৃত Python সিমুলেশন):**

```python
import math

# ভালো PCB প্যাচের ফিচার ভেক্টর: (solder_gloss, copper_ratio, edge_sharpness)
memory_bank = [
    (0.82, 0.45, 0.78),
    (0.80, 0.47, 0.81),
    (0.84, 0.44, 0.79),
    (0.79, 0.46, 0.77),
    (0.83, 0.45, 0.80),
]

def anomaly_score(patch, bank):
    # Memory Bank-এর সবচেয়ে কাছের ভালো প্যাচের সাথে Euclidean দূরত্ব
    return min(math.dist(patch, b) for b in bank)

test_patches = [
    ("Normal_PCB_01", (0.81, 0.46, 0.79), 0),
    ("Normal_PCB_02", (0.83, 0.44, 0.80), 0),
    ("Normal_PCB_03", (0.78, 0.47, 0.76), 0),
    ("Defect_SolderBridge", (0.95, 0.62, 0.55), 1),
    ("Defect_MissingResistor", (0.42, 0.18, 0.30), 1),
    ("Defect_MicroCrack", (0.77, 0.45, 0.52), 1),
]

threshold = 0.08
tp = fp = tn = fn = 0
for name, feat, label in test_patches:
    score = anomaly_score(feat, memory_bank)
    pred = 1 if score > threshold else 0
    status = "ANOMALY" if pred else "OK"
    print(f"{name:24s} | Distance: {score:.4f} | Pred: {status}")
    if pred == 1 and label == 1: tp += 1
    elif pred == 1 and label == 0: fp += 1
    elif pred == 0 and label == 0: tn += 1
    else: fn += 1

precision = tp / (tp + fp)
recall = tp / (tp + fn)
print(f"Summary -> TP={tp}, FP={fp}, TN={tn}, FN={fn} | Precision={precision*100:.1f}%, Recall={recall*100:.1f}%")
```

* **যাচাইকৃত আউটপুট (Verified Output):**
```text
Normal_PCB_01            | Distance: 0.0173 | Pred: OK
Normal_PCB_02            | Distance: 0.0100 | Pred: OK
Normal_PCB_03            | Distance: 0.0173 | Pred: OK
Defect_SolderBridge      | Distance: 0.3142 | Pred: ANOMALY
Defect_MissingResistor   | Distance: 0.6605 | Pred: ANOMALY
Defect_MicroCrack        | Distance: 0.2510 | Pred: ANOMALY
Summary -> TP=3, FP=0, TN=3, FN=0 | Precision=100.0%, Recall=100.0%
```

* **Edge Cases ও Failure Modes:**
  1. **Lighting Drift (আলোর পরিবর্তন):** কারখানায় সকাল আর বিকেলের আলো বদলে গেলে ভালো পণ্যকেও মডেল Anomaly বলে ভুল করে (False Positive)। সমাধান: কনভেয়ার বেল্টের ওপর ধ্রুবক LED Ring Light ও ডিফিউজার বক্স ব্যবহার করা।
  2. **Alignment Shift (অবস্থান সরে যাওয়া):** বস্তু বাঁকা হয়ে থাকলে প্যাচের ফিচার বদলে যেতে পারে। সমাধান: আগে একটি হালকা Homography/Centroid Alignment স্টেপ চালানো।
  3. **Threshold Trade-off:** থ্রেশহোল্ড খুব কম হলে ভালো পণ্য বাতিল হয় (False Reject), আর বেশি হলে ত্রুটিপূর্ণ পণ্য বাজারে চলে যায় (False Escape)।

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | কারখানা মালিক চায় শূন্য ত্রুটি ও কম অপচয়; প্রোডাকশন লাইন চায় দ্রুত গতি; গ্রাহক চায় ১০০% নির্ভরযোগ্য পণ্য। |
| **Dominant Strategy** | False Escape (খারাপ পণ্য গ্রাহকের হাতে যাওয়া)-এর দাম False Reject (ভালো পণ্য পুনরায় চেক করা)-এর চেয়ে ১০০ গুণ বেশি। তাই Asymmetric Loss ফাংশন দিয়ে থ্রেশহোল্ড সেট করাই Dominant Strategy। |
| **Red-Ocean / Exploitation Trap** | অসাধু সরবরাহকারী ত্রুটিপূর্ণ ব্যাচ ভালো ব্যাচের সাথে মিশিয়ে পাঠাতে চায়; Automated Visual QC সেই তথ্য-অসমতা (Information Asymmetry) ধ্বংস করে দেয়। |
| **Second-Order Effects** | Zero-Defect অটোমেশন শুধু খারাপ পণ্য বাদ দেয় না — কোন মেশিনে কখন ত্রুটি বাড়ছে তার আগাম সতর্কতা দিয়ে পুরো কারখানার অপচয় কমায়। |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

* **সৃষ্টিতত্ত্ব ও বিনয়:** ইসলামে কাজের নিখুঁত মানদণ্ডকে বলা হয় **ইহসান (Ihsan)** বা **ইতকান (Itqan)** — নবী (সা.) বলেছেন, *"নিশ্চয়ই আল্লাহ ভালোবাসেন যে তোমাদের কেউ কোনো কাজ করলে তা যেন নিখুঁতভাবে (ইতকানের সাথে) করে।"* (বায়হাকী)। Zero-Defect QC হলো সেই নিখুঁত কাজ নিশ্চিত করার আধুনিক প্রযুক্তি।
* **নৈতিক সীমারেখা (Red Lines):** ত্রুটিযুক্ত পণ্য গোপন করে গ্রাহককে ঠকানো স্পষ্ট প্রতারণা। আবার কোনো কারখানায় শ্রমিকদের ওপর অমানবিক নজরদারির কাজে ভিশন সিস্টেম ব্যবহার না করে তা কেবল পণ্যের মান উন্নয়ন ও নিরাপত্তায় ব্যবহার করা উচিত।
* **আত্মমূল্যায়ন প্রশ্ন:** আমি যখন নিজের কোনো কাজ বা পণ্য তৈরি করি, তখন কেউ দেখছে না জেনেও কি তার ভেতরের সূক্ষ্ম ত্রুটি সংশোধন করার সৎসাহস রাখি?

## ৭. Ultra-Creativity & Cross-Domain Synthesis (জিনিয়াস সংযোগ)

* **Cross-Domain সংযোগ:** মানুষের **Immune System (রোগ প্রতিরোধ ব্যবস্থা)** ঠিক PatchCore-এর মতোই কাজ করে! T-Cell গুলো শরীরের নিজের 'সুস্থ কোষ' (Self / Normal) চিনে রাখে; ফলে দুনিয়ার যেকোনো নতুন অচেনা ভাইরাস (Non-Self / Anomaly) ঢুকলেই তাকে আক্রমণ করে!
* **ESP ও হার্ডওয়্যার সংযোগ:** একটি সাধারণ **ESP** ক্যামেরা মডিউলের সাথে ফিক্সড LED লাইট বসিয়ে স্থানীয় মোবাইল রিপেয়ার শপ বা ছোট ফ্যাক্টরিতে PCB সোল্ডারিং বা ফসলের বীজের মান যাচাইয়ের জন্য লো-কস্ট Anomaly Inspector বানানো যায় — যেখানে মাত্র ২০টি ভালো নমুনার গড় কালার/এজ ফিচার ESP-র ফ্ল্যাশ মেমোরিতে Memory Bank হিসেবে সেভ থাকে!
* **"What If?" চ্যালেঞ্জ:** কী হবে যদি একটি **ESP** ক্যামেরা ও মাইক্রোফোন একসাথে ব্যবহার করে শুধু ছবি নয়, বরং মেশিনের ছবি + শব্দের যৌথ Memory Bank বানিয়ে কারখানার যেকোনো অজানা যান্ত্রিক ত্রুটি আগেই ধরে ফেলা যায়?

## ৮. Build-from-Scratch Challenge (হাতেকলমে প্রমাণ)

1. **Level 0–1 (৳০ ঘরোয়া এক্সপেরিমেন্ট ও Feynman Test):** একটি সাদা কাগজে ১০টি একদম সমান ও পরিষ্কার চাল বা মটরশুঁটি সাজিয়ে রাখো। এরপর তোমার ছোট ভাই বা বন্ধুকে চোখ বন্ধ করে সেগুলোর মধ্যে ১টি ভাঙা বা কালো দাগযুক্ত দানা মিশিয়ে দিতে বলো। এবার চোখ খুলে দেখো তুমি কত মিলিসেকেন্ডে সেটা আলাদা করতে পারো — তুমি কিন্তু আগে ভাঙা দানাটা দেখোনি, শুধু 'ভালো দানা কেমন হয়' তা জানার কারণেই ধরে ফেলেছ! এরপর ৫ বছরের শিশুকে 'আসল নোট বনাম জাল নোট' গল্প দিয়ে Anomaly Detection বুঝিয়ে **Feynman Test** পাস করো।
2. **Level 2–3 (Builder / Engineer):** উপরের Python কোডে আরও ২টি নতুন অচেনা ত্রুটি (যেমন `Defect_BurntIC`) যোগ করে `threshold = 0.05` বনাম `0.15` বসিয়ে দেখো Precision ও Recall কীভাবে বদলায়। এরপর `ESP` ক্যামেরা বা ওয়েবক্যাম থেকে ১০টি ভালো ছবির গড় হিস্টোগ্রাম বের করে একটি লাইভ Anomaly Detector বানাও।
3. **PhD+ (Research & Invention):** **PatchCore (Roth et al., CVPR 2022)** পেপারে ব্যবহৃত *Greedy Coreset Subsampling* অ্যালগরিদমটি বিশ্লেষণ করো এবং কীভাবে Memory Bank-এর ৯০% ডেটা বাদ দিয়েও ৯৯% নির্ভুলতা বজায় রাখা যায় তা কোডে প্রমাণ করো।

## ৯. নিজেকে যাচাই করো (Self-Check Questions)

1. সাধারণ Object Detection (যেমন YOLO)-এর বদলে কারখানায় কেন Unsupervised Anomaly Detection বেশি কার্যকর?
<details>
<summary>উত্তর দেখো</summary>
কারণ কারখানায় ভালো পণ্যের ছবি প্রচুর পাওয়া যায়, কিন্তু ত্রুটির ধরন অসীম ও বিরল। Unsupervised Anomaly Detection শুধু ভালো পণ্যের ছবি শিখেই যেকোনো অচেনা ত্রুটি ধরে ফেলতে পারে।
</details>

2. PatchCore-এ পুরো ছবির বদলে ছোট ছোট Patch-এর ফিচার তুলনা করা হয় কেন?
<details>
<summary>উত্তর দেখো</summary>
পুরো ছবির গড় ফিচার নিলে ক্ষুদ্র স্ক্র্যাচ বা মাইক্রো-ফাটলের সিগন্যাল চাপা পড়ে যায়। Patch-লেভেলে তুলনা করলে একদম ছোট ত্রুটিও ধরা পড়ে এবং ত্রুটির সঠিক অবস্থান (Heatmap) পাওয়া যায়।
</details>

3. উপরের Python সিমুলেশনে `Normal_PCB_01`-এর দূরত্ব `0.0173` আর `Defect_MicroCrack`-এর দূরত্ব `0.2510` হওয়ার কারণ কী?
<details>
<summary>উত্তর দেখো</summary>
কারণ `Normal_PCB_01`-এর ফিচার ভেক্টর Memory Bank-এর ভালো ভেক্টরগুলোর খুব কাছাকাছি, কিন্তু `Defect_MicroCrack`-এর `edge_sharpness` (`0.52`) স্বাভাবিক মান (`0.77–0.81`) থেকে অনেক দূরে সরে গেছে।
</details>

## ১০. Mastery Checklist ও নেভিগেশন

- [ ] `Feynman Test` পাস করেছি (আসল নোটের উপমা দিয়ে ৫ বছরের শিশুকে বোঝাতে পারি)।
- [ ] `Normal Manifold`, `Reconstruction Error` ও `PatchCore Memory Bank` বুঝেছি।
- [ ] `Lighting Drift` ও `Asymmetric Loss` (Game Theory) বিশ্লেষণ করেছি।
- [ ] **Build-from-Scratch Challenge** ও Python সিমুলেশন সম্পন্ন করেছি।

| পূর্ববর্তী অধ্যায় | মূল সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 17: Multi-Object Tracking](../17-multi-object-tracking-kalman-sort-and-bytetrack/lesson-17-multi-object-tracking-kalman-sort-and-bytetrack.md) | [Part-00-Master-Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | `Lesson 19 (আসছে)` |
