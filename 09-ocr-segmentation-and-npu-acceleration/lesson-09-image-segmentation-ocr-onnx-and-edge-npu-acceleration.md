# Lesson 09: Image Segmentation, OCR, ONNX ও Edge NPU Acceleration

> **টার্গেট লেভেল:** Zero Level থেকে Production Edge Vision Engineer  
> **সময়:** ২৫–৩০ মিনিট  
> **পূর্ববর্তী লেসন:** [Lesson 08: Stereo Depth, Thermal Vision, Optical Flow ও Edge AI Safety](../08-depth-thermal-and-optical-flow/lesson-08-stereo-depth-thermal-vision-optical-flow-and-edge-safety.md)

---

## ১. হুক ও প্রচলিত ভুল ধারণা (Hook & Common Myth)

তুমি যদি একটা ফসলের পাতার ছবিতে শুধু চারকোনা বাক্স (`Bounding Box`) আঁকো, তবে জানা যাবে পাতাটি কোথায় আছে—কিন্তু পাতার ঠিক কত শতাংশ রোগে আক্রান্ত হয়েছে, তা কি নিখুঁতভাবে মাপা যাবে? না! আবার একটি গাড়ির নম্বরপ্লেট বা দোকানের মিটার রিডিং ক্যামেরা দিয়ে পড়ে ডিজিটাল সংখ্যায় রূপান্তর করতে হলে শুধু বস্তু চিনলেই হবে না, অক্ষর পড়তে হবে! প্রথমটির সমাধান হলো **Image Segmentation**, দ্বিতীয়টির নাম **OCR (Optical Character Recognition)**, আর এগুলোকে ছোট ডিভাইসে সুপারফাস্ট চালানোর গোপন চাবিকাঠি হলো **ONNX ও Edge NPU**।

- **প্রচলিত ভুল ধারণা (Common Myth):** "যে মডেল `PyTorch`-এ ট্রেইন করা হয়েছে, সেটি সরাসরি যেকোনো ছোট ডিভাইস বা ক্যামেরায় একই গতিতে চলবে।"
- **আসল সত্য:** `PyTorch` ট্রেইনিংয়ের জন্য দারুণ, কিন্তু ছোট Edge ডিভাইসে (যেমন Raspberry Pi, Jetson, স্মার্টফোন বা `ESP` সহযোগী সিস্টেম) চালাতে হলে মডেলটিকে **ONNX** বা **TFLite** ফরম্যাটে রূপান্তর করে, `INT8 Quantization` করে বিশেষায়িত **NPU (Neural Processing Unit)**-তে চালাতে হয়—তাতে গতি ৫ থেকে ২০ গুণ বেড়ে যায়!

---

## ২. ELI5 গল্প ও Read-Aloud অংশ (সহজ ভাষায় বোঝা)

### গল্প: রঙপেন্সিল দিয়ে নিখুঁত রং করা, সর্বজনীন অনুবাদক আর বিশেষ রান্নার মেশিন
ধরো, একটি পাতার ছবিতে পোকা খাওয়া অংশ চিহ্নিত করতে হবে। **Object Detection** পাতার চারপাশে শুধু একটা চারকোনা ঘর এঁকে দেয়। কিন্তু **Image Segmentation** যেন একজন দক্ষ শিল্পী, যে পিক্সেল ধরে ধরে ঠিক পোকা খাওয়া অংশটুকু লাল রঙে আর সুস্থ অংশটুকু সবুজ রঙে ভরাট করে দেয়!

এবার ভাবো, একজন `PyTorch` ভাষায় কথা বলে, আরেকজন `TensorFlow` ভাষায়। তাদের মডেল যদি সব যন্ত্রে চালাতে চাও, তবে একটি **সর্বজনীন ফাইল ফরম্যাট** লাগে—যেন সব প্রিন্টারে PDF চলে! AI মডেলের সেই PDF ফরম্যাটটির নামই **ONNX (Open Neural Network Exchange)**।

আর একটি সাধারণ `CPU` হলো এমন এক শেফ, যিনি একে একে সব কাজ করেন। কিন্তু **NPU (Neural Processing Unit)** হলো এমন এক অটোমেটিক রুটি বানানোর মেশিন, যে শুধু একটা কাজই জানে (Matrix Multiplication), কিন্তু এক সেকেন্ডে হাজারো গুণ-যোগ একসাথে করে ফেলে, তাও খুব কম বিদ্যুৎ খরচে!

### Read-Aloud অংশ (জোরে পড়ার জন্য)
আজ আমরা বাস্তব জীবনের Edge Vision প্রজেক্টের চারটি শক্তিশালী প্রযুক্তি শিখছি: Image Segmentation, OCR, ONNX এবং Edge NPU Acceleration। Object Detection শুধু বস্তুর চারপাশে একটি চারকোনা বাক্স আঁকে, কিন্তু Image Segmentation প্রতিটি পিক্সেল আলাদা করে চিহ্নিত করে। এর ফলে ড্রোন থেকে জমির আগাছা বা রোগাক্রান্ত পাতার নিখুঁত ক্ষেত্রফল মাপা সম্ভব হয়। অন্যদিকে OCR বা Optical Character Recognition ক্যামেরার ছবি থেকে লেখা ও সংখ্যা পড়ে নিতে পারে, যেমন বিদ্যুৎ মিটারের রিডিং বা গাড়ির নম্বরপ্লেট। এই মডেলগুলোকে যেকোনো হার্ডওয়্যারে দ্রুত চালানোর জন্য ONNX নামের সার্বজনীন ফরম্যাটে রূপান্তর করা হয় এবং NPU বা Neural Processing Unit-এর মাধ্যমে কম বিদ্যুৎ খরচে রিয়েল টাইমে চালানো হয়।

---

## ৩. First Principles Breakdown ও পাইপলাইন ডায়াগ্রাম

1. **Image Segmentation-এর ২ ধরন:**
   - **Semantic Segmentation:** একই ধরনের সব বস্তুকে এক রঙে চিহ্নিত করা (যেমন ছবির সব "রাস্তা" নীল, সব "গাছ" সবুজ)।
   - **Instance Segmentation (`YOLO-Seg`, `SAM`):** প্রতিটি আলাদা বস্তুকে আলাদা নম্বর দেওয়া (যেমন `আম-১`, `আম-২`, `আম-৩`)।
2. **OCR Pipeline (২ ধাপ):**
   - **Text Detection:** ছবিতে লেখা কোথায় আছে তা খুঁজে বের করা।
   - **Text Recognition:** সেই কাটা অংশ থেকে অক্ষর ও সংখ্যা পড়া (যেমন `PaddleOCR`, `Tesseract`)।
3. **ONNX + Quantization + Edge NPU:**
   - `FP32` (৩২-বিট দশমিক সংখ্যা) থেকে `INT8` (৮-বিট পূর্ণসংখ্যা)-তে নামিয়ে আনলে মডেলের সাইজ **৪ গুণ কমে** এবং `NPU`-তে বিদ্যুৎ খরচ নাটকীয়ভাবে কমে যায়।

```mermaid
flowchart LR
    A["Camera Frame (RGB Image)"] --> B["Pre-Processing (Resize + Normalize)"]
    B --> C["ONNX / TFLite INT8 Model"]
    C --> D["Edge NPU / Accelerator (Fast Matrix Ops)"]
    D --> E1["Segmentation Mask (Pixel-Level Area)"]
    D --> E2["OCR Output (Meter / Plate Text)"]
    E1 & E2 --> F["Action Controller (ESP Relay / Drone Spray)"]
```

---

## ৪. গভীর বিজ্ঞান, কোড ও ইঞ্জিনিয়ারিং স্তর (Deep Code, Table & Edge Cases)

### ১. `PyTorch` মডেলকে `ONNX`-এ এক্সপোর্ট ও রান করা (`Python` উদাহরণ)

```python
import onnxruntime as ort
import numpy as np

# ONNX Runtime দিয়ে দ্রুত Inference (CPU বা NPU Execution Provider)
session = ort.InferenceSession("leaf_seg_int8.onnx", providers=["CPUExecutionProvider"])

# ডামি 256x256 RGB ইমেজ টেনসর (Batch=1, Channels=3, H=256, W=256)
dummy_img = np.random.randn(1, 3, 256, 256).astype(np.float32)

input_name = session.get_inputs()[0].name
mask_output = session.run(None, {input_name: dummy_img})[0]
print("Segmentation Mask Shape:", mask_output.shape)
```

### ২. Segmentation-এর নির্ভুলতা মাপার সূত্র (**IoU — Intersection over Union**)

$$\text{IoU} = \frac{\text{Area of Overlap (AI Mask } \cap \text{ True Mask)}}{\text{Area of Union (AI Mask } \cup \text{ True Mask)}}$$

- $\text{IoU} = 1.0$ মানে ১০০% নিখুঁত মিল; বাস্তব প্রজেক্টে $\text{IoU} \ge 0.75$ সাধারণত খুব ভালো ধরা হয়।

### ৩. CPU বনাম GPU বনাম Edge NPU তুলনা

| প্রসেসর | প্রধান শক্তি | বিদ্যুৎ খরচ (Power) | আদর্শ ব্যবহার |
| :--- | :--- | :--- | :--- |
| **CPU** | যেকোনো সাধারণ লজিক ও কন্ট্রোল | মাঝারি | ছোট `ESP` লজিক ও প্রি-প্রসেসিং |
| **Desktop GPU** | বিশাল প্যারালাল ক্ষমতা | অনেক বেশি (১৫০–৪৫০W) | বড় `AI` মডেল ট্রেনিং |
| **Edge NPU** (Hailo, Coral, Jetson, Phone NPU) | `INT8` ম্যাট্রিক্স গুণে অতি দ্রুত | অত্যন্ত কম (২–১৫W) | ড্রোন, রোভার, স্মার্ট ক্যামেরায় ২৪/৭ রিয়েল-টাইম ভিশন |

### ৪. বাস্তব Edge Cases
- **Motion Blur ও Glare in OCR:** বিদ্যুৎ মিটারের কাচে রোদের ঝলকানি (`Glare`) পড়লে বা ক্যামেরা নড়ে গেলে `OCR` `8`-কে `3` বা `0`-কে `O` পড়ে ফেলতে পারে। সমাধান: ফিক্সড লাইটিং (`LED Ring`) এবং পরপর ৩ ফ্রেমের ভোটিং (`Majority Voting`)।
- **Quantization Accuracy Drop:** কিছু সূক্ষ্ম `Segmentation` মডেল `INT8`-এ নামালে সীমানা ঝাপসা হয়ে যায়; তখন `Calibration Dataset` (বাস্তব পরিবেশের ১০০–৫০০ ছবি) দিয়ে `Post-Training Quantization` করতে হয়।
- **Memory Bandwidth Bottleneck:** `NPU` খুব দ্রুত হলেও `Camera -> RAM -> NPU` ছবি কপি করতে সময় লাগলে `FPS` কমে যায়।

---

## ৫. Game Theory ও World Lens

| বিশ্লেষণের দিক | বাস্তব প্রয়োগ |
| :--- | :--- |
| **Edge vs. Cloud Cost Equation** | একটি ক্যামেরার ভিডিও ২৪/৭ ক্লাউডে পাঠালে ইন্টারনেট বিল ও সার্ভার খরচ আকাশছোঁয়া হয়। `ONNX + Edge NPU` দিয়ে ডিভাইসেই প্রসেস করে শুধু টেক্সট রেজাল্ট (যেমন মিটার রিডিং বা রোগের অ্যালার্ট) পাঠালে খরচ ৯৯% কমে। |
| **Hardware Portability (`ONNX`)** | কোনো নির্দিষ্ট চিপ কোম্পানির ওপর নির্ভরশীল না হয়ে (`Vendor Lock-in` এড়িয়ে) `ONNX`-এ মডেল রাখলে ভবিষ্যতে সস্তা বা দ্রুত নতুন `NPU` এলেই সহজে সুইচ করা যায়। |
| **Precision Pays Off** | কৃষিতে শুধু রোগের উপস্থিতি নয়, `Segmentation` দিয়ে আক্রান্ত শতকরা হার মাপলে সঠিক মাত্রার জৈব চিকিৎসা দেওয়া যায়। |

---

## ৬. নৈতিকতা ও ধার্মিকতার নোঙর (Ethical & Moral Anchor)

ক্যামেরাভিত্তিক `OCR` ও `Segmentation` মানুষের মুখ, গাড়ির নম্বরপ্লেট এবং ব্যক্তিগত নথি স্বয়ংক্রিয়ভাবে পড়ে ফেলতে পারে। **Edge AI**-এর সবচেয়ে বড় নৈতিক সুবিধা হলো **Privacy by Design**—ছবি ক্লাউডে আপলোড না করে ডিভাইসের ভেতরেই প্রসেস করে তাৎক্ষণিক মুছে ফেলা যায়, যাতে মানুষের ব্যক্তিগত গোপনীয়তা অক্ষুণ্ণ থাকে। অনুমতি ছাড়া নজরদারি (Surveillance) নয়, বরং কৃষি, নিরাপত্তা ও মানুষের জীবন সহজ করতেই এই প্রযুক্তি ব্যবহার করতে হবে।

---

## ৭. Ultra-Creativity ও Cross-Domain Synthesis

- **ESP + Edge OCR মিটার রিডার:** পুরোনো অ্যানালগ বা ডিজিটাল বিদ্যুৎ/পানির মিটারের সামনে একটি ছোট ক্যামেরা ও `ESP` বসিয়ে প্রতিদিন সকালে মিটারের সংখ্যা পড়ে `MQTT`-তে পাঠালে বাড়ির বিদ্যুৎ খরচের রিয়েল-টাইম গ্রাফ বানানো সম্ভব!
- **Mobile Repair Lab + Segmentation:** ভাঙা বা পুড়ে যাওয়া মাদারবোর্ডের ছবিতে `Segmentation` চালিয়ে ড্যামেজড প্যাড বা মিসিং কম্পোনেন্ট স্বয়ংক্রিয়ভাবে হাইলাইট করার অ্যাসিস্ট্যান্ট তৈরি করা যায়।

---

## ৮. Build-from-Scratch Challenge (৳০ হোম এক্সপেরিমেন্টসহ)

### ৳০ হোম এক্সপেরিমেন্ট: গ্রাফ পেপারে হাতে-কলমে "Segmentation & IoU"
1. একটি ছককাটা কাগজ (বা খাতায় ১০×১০ ঘর এঁকে) তার ভেতরে একটি গাছের পাতা আঁকো।
2. পাতার চারপাশে একটি চারকোনা বাক্স (`Bounding Box`) আঁকো এবং গোনো বাক্সে মোট কতটি ঘর আছে (ধরো ৫০টি)।
3. এবার শুধু পাতার ভেতরের ঘরগুলো রং করো (`Segmentation Mask`) এবং গোনো (ধরো ২৮টি)।
4. **শিক্ষা:** `Bounding Box` তোমাকে বলেছিল পাতা ৫০ ঘর জুড়ে আছে (ভুল প্রায় দ্বিগুণ!), কিন্তু `Segmentation` তোমাকে নিখুঁত ২৮ ঘর ক্ষেত্রফল দিল!

### প্র্যাকটিক্যাল চ্যালেঞ্জ
একটি ফ্রি অনলাইন Colab নোটবুকে `onnxruntime` ইনস্টল করে একটি প্রি-ট্রেইনড `YOLO-Seg` বা `Tesseract OCR` দিয়ে তোমার হাতে লেখা একটি সংখ্যার ছবি পড়ে দেখো, আলো কম-বেশি করলে ফলাফল কীভাবে বদলায়।

---

## ৯. নিজেকে যাচাই করো (Self-Check Questions)

1. `Object Detection` আর `Image Segmentation`-এর মূল পার্থক্য কী?
2. `ONNX` ফরম্যাট ব্যবহার করলে হার্ডওয়্যার পরিবর্তনের সময় কী সুবিধা পাওয়া যায়?
3. একটি `NPU` কীভাবে সাধারণ `CPU`-র চেয়ে অনেক কম বিদ্যুৎ খরচে `AI` মডেল চালাতে পারে?

---

## ১০. Mastery Checklist

- [ ] আমি `Semantic Segmentation`, `Instance Segmentation` এবং `IoU` সূত্রটি বুঝতে পারি।
- [ ] আমি `OCR`-এর ২-ধাপের পাইপলাইন (`Detection + Recognition`) এবং `Glare/Blur` সমস্যার সমাধান জানি।
- [ ] আমি জানি `ONNX`, `INT8 Quantization` এবং `Edge NPU` কীভাবে রিয়েল-টাইম পারফরম্যান্স বাড়ায়।
- [ ] আমি ছককাটা কাগজে ৳০ হোম এক্সপেরিমেন্ট করে `Bounding Box` বনাম `Segmentation`-এর পার্থক্য দেখেছি।

---

## ১১. ন্যাভিগেশন (Navigation)

| পূর্ববর্তী লেসন | মাস্টার ইনডেক্স | অডিও স্ক্রিপ্ট |
| :--- | :--- | :--- |
| [Lesson 08: Stereo Depth, Thermal ও Edge Safety](../08-depth-thermal-and-optical-flow/lesson-08-stereo-depth-thermal-vision-optical-flow-and-edge-safety.md) | [Part 00: Master Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | [Lesson 09 অডিও স্ক্রিপ্ট](lesson-09-audio-script.txt) |
