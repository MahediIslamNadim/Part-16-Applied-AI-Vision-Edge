# Lesson 20: Offline Speech Recognition (ASR), VAD, Mel-Spectrogram (MFCC) ও CTC Decoding — ইন্টারনেট ছাড়াই ছোট ডিভাইস কীভাবে মানুষের কথা শুনে টেক্সটে রূপান্তর করে?

> **এক লাইনের মূল কথা:** এই অধ্যায় শেষ করলে তুমি বুঝতে পারবে কীভাবে `VAD` (Voice Activity Detection), `Mel-Spectrogram / MFCC` এবং `CTC` (Connectionist Temporal Classification) ডিকোডিং ব্যবহার করে একটি অফলাইন `Edge AI` ডিভাইস মানুষের অডিও তরঙ্গকে (ধীরে বা দ্রুত যেভাবেই বলা হোক) নির্ভুল টেক্সটে রূপান্তর করে।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-16-Applied-AI-Vision-Edge` |
| **Difficulty Tier** | `Level 0: Kids -> Level 3: Engineer / PhD+` |
| **আনুমানিক সময়** | `৫০ মিনিট পড়া + ৯০ মিনিট Build Challenge` |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 04: Wake-Word ও Anomaly Detection on ESP](../04-audio-and-sensor-ai/lesson-04-voice-wake-word-and-anomaly-detection-on-esp.md), [Lesson 11: Edge VLM, VLA ও Neural Audio](../11-multimodal-edge-ai-vla-and-neural-audio/lesson-11-vla-models-edge-vlm-neural-audio-and-low-power-esp-ai.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-03-Core-Science`, `Part-15-AI-Math-and-Deep-Learning`, `Part-07-PCB-and-Embedded` |
| **Audio / Visual লিংক** | [Lesson 20 Audio Script](./lesson-20-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** তুমি যখন বলো "হ্যালো", তখন হয়তো তা আধা সেকেন্ডে শেষ হয়। আবার তোমার বন্ধু যদি টেনে বলে "হ্যাআআআলোওওও", তবে তা ২ সেকেন্ড সময় নেয়! দুটি অডিওর দৈর্ঘ্য ৪ গুণ আলাদা, কণ্ঠস্বরের তীক্ষ্ণতা আলাদা, ব্যাকগ্রাউন্ডে ফ্যানের আওয়াজও আছে—তবু অফলাইন `Whisper Tiny` বা `Vosk` কীভাবে নিমেষেই দুটোকেই ঠিক **"HELLO"** বলে চিনে ফেলে? তাছাড়া ইন্টারনেট ছাড়া ২৪ ঘণ্টা মাইক্রোফোন চালু রাখলেও ডিভাইসের ব্যাটারি শেষ হয় না কেন?
* **প্রচলিত ভুল ধারণা (Common Myth):** অনেকেই ভাবেন, *"কম্পিউটার বোধহয় মানুষের কথাকে সরাসরি অডিও ওয়েভের সাথে মিলিয়ে চেনে, আর সারাক্ষণ ভারী AI মডেল চালিয়ে রাখে!"* বাস্তবে কোনো `ASR` (Automatic Speech Recognition) সিস্টেম সরাসরি কাঁচা ওয়েভ দেখে না—প্রথমে একটি অতি হালকা **VAD** (Voice Activity Detector) নীরবতা বাদ দেয়, তারপর অডিওকে মানুষের কানের মতো রঙিন ছবিতে (**Mel-Spectrogram / MFCC**) বদলে ফেলে, এবং শেষে **CTC** অ্যালগরিদম টেনে বলা অক্ষরগুলোকে নিখুঁতভাবে সংকুচিত করে আসল শব্দ বের করে!

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):** মনে করো তুমি একটা দোকানের ক্যাশিয়ার। সারা দিন দোকান ফাঁকা থাকলে তুমি আরামে বিশ্রাম নাও, আর দরজার ঘণ্টা বাজলেই (`VAD`) কেবল উঠে বসো। এবার একজন ক্রেতা এসে খুব টেনে টেনে বলল: `"H-H-E-E-L-L-O-O"`। তুমি তো আর খাতায় `"HHEELLOO"` লিখবে না! তুমি পরপর এক অক্ষরগুলোকে একটা করে লিখে ফেলবে `"HELO"`—কিন্তু দাঁড়াও! `"HELLO"` বানানে তো দুটো `"L"` আছে! তাহলে বুঝবে কীভাবে কোথায় একটা `"L"` আর কোথায় দুটো `"L"`? তাই ক্রেতা দুটো `"L"`-এর মাঝখানে একটি অদৃশ্য শ্বাস বা বিরতি (`Blank Token '-'`) দেয়: `"H-H-(-)-E-L-L-(-)-L-O"`। এখন তুমি বিরতির দুই পাশের `"L"`-কে আলাদা রেখে নিখুঁতভাবে **"HELLO"** লিখে ফেলতে পারো! এটাই `CTC Decoding`-এর জাদু!
* **Mentor / Parent Read-Aloud Script:**
  > "তুমি কি কখনো খেয়াল করেছ, আমরা যখন 'হ্যালো' শব্দটা তাড়াতাড়ি বলি আর খুব আস্তে টেনে বলি, দুটোই আমাদের কান একই শব্দ হিসেবে চেনে? তোমার কী মনে হয়, কম্পিউটারকে যদি প্রতি ২০ মিলিসেকেন্ড পরপর একটি করে অক্ষর আন্দাজ করতে হয়, তবে সে কীভাবে টেনে বলা শব্দ আর ডাবল অক্ষরের পার্থক্য বুঝবে?"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

1. **মৌলিক নিয়ম ১ (VAD — Voice Activity Detection):** মানুষ সাধারণত সারা দিনে মাত্র ৫–১০% সময় কথা বলে; বাকি ৯০% সময় ঘরে থাকে নীরবতা বা ফ্যানের একঘেয়ে শব্দ। একটি অতি হালকা `VAD` (Energy RMS বা `Silero VAD`) প্রতি ২০ মিলিসেকেন্ড ফ্রেমে পরীক্ষা করে—এখানে কি সত্যি মানুষের কণ্ঠ আছে? না থাকলে ভারী `ASR` মডেল ঘুমিয়ে থাকে, ফলে `CPU` ও ব্যাটারি ৮০%+ বেঁচে যায়!
2. **মৌলিক নিয়ম ২ (Mel-Spectrogram ও MFCC — কানের মতো শোনা):** মানুষের কান লিনিয়ার স্কেলে শোনে না; আমরা `200 Hz` আর `400 Hz`-এর পার্থক্য খুব সূক্ষ্মভাবে বুঝি, কিন্তু `8000 Hz` আর `8200 Hz` আমাদের কাছে প্রায় একই শোনায়। তাই `FFT`-এর পর ফ্রিকোয়েন্সিকে **Mel Scale**-এ রূপান্তর করে ২-ডি ছবি (`Mel-Spectrogram`) বা কমপ্যাক্ট `MFCC` ফিচার বানানো হয়—যেন `Vision AI` ছবির মতোই শব্দকে দেখতে পায়!
3. **মৌলিক নিয়ম ৩ (Alignment-Free CTC Decoding):** অডিওতে কোন মিলিসেকেন্ডে `"H"` শুরু হয়ে `"E"` শেষ হলো তা আগে থেকে জানা থাকে না। **CTC (Connectionist Temporal Classification)** প্রতিটি `20 ms` ফ্রেমের জন্য একটি অক্ষর অথবা বিশেষ **Blank (`-`)** টোকেন আউটপুট দেয়। তারপর দুই ধাপে ডিকোড করে: (ক) পরপর একই অক্ষরগুলোকে একত্র (`Collapse`) করে, এবং (খ) সব `-` (Blank) মুছে দেয়!

```mermaid
flowchart LR
    A["মাইক্রোফোন / I2S Audio (16 kHz)"] --> B["VAD (নীরবতা বাদ দেওয়া)"]
    B -->|"কণ্ঠ শনাক্ত হয়েছে"| C["STFT ও Mel-Spectrogram / MFCC (20 ms Frames)"]
    C --> D["Edge ASR Neural Net (CNN / Conformer / Whisper)"]
    D --> E["CTC Greedy / Beam Decoder (Blank '-' ব্যবহার করে Collapse)"]
    E --> F["পরিষ্কার অফলাইন টেক্সট আউটপুট"]
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

* **মূল সমীকরণ / সূত্র:**
  ১. **Hertz থেকে Mel Scale রূপান্তর:** মানুষের কানের লগারিদমিক অনুভূতির সূত্র:
  $$m(f) = 2595 \cdot \log_{10}\left(1 + \frac{f}{700}\right)$$
  ২. **Frame Energy (RMS) — VAD-এর মূল ভিত্তি:** $N$ স্যাম্পলের একটি `20 ms` অডিও ফ্রেমের শক্তি:
  $$E_{\text{RMS}} = \sqrt{\frac{1}{N}\sum_{n=0}^{N-1} x[n]^2}$$
  ৩. **CTC Conditional Probability:** সব বৈধ ফ্রেম-অ্যালাইনমেন্ট $\pi$ যাদের কলাপ্স ফাংশন $\mathcal{B}(\pi) = Y$ (আসল টেক্সট), তাদের সম্ভাবনার যোগফল:
  $$P(Y \mid X) = \sum_{\pi \in \mathcal{B}^{-1}(Y)} \prod_{t=1}^{T} p(\pi_t \mid X)$$

* **কোড / সিমুলেশন (Python — শূন্য ডিপেন্ডেন্সি `VAD` + `CTC Greedy Decoder`):**
  নিচের Python কোডটি ১০টি `20 ms` অডিও ফ্রেমের ওপর `Energy VAD` চালিয়ে ৪০% অপ্রয়োজনীয় হিসাব বাঁচায়, এবং প্রমাণ করে কেন `CTC`-তে Blank টোকেন (`-`) না থাকলে `"HELLO"` ভেঙে `"HELO"` হয়ে যায়!

```python
# Step 1: Energy-Based VAD on 10 frames (20 ms each)
frame_rms = [0.012, 0.015, 0.145, 0.230, 0.198, 0.265, 0.180, 0.110, 0.018, 0.011]
vad_thresh = 0.050
speech_frames = [i for i, e in enumerate(frame_rms) if e >= vad_thresh]

# Step 2: CTC Greedy Collapse Decoding ('-' = Blank Token)
def ctc_greedy_decode(seq, blank="-"):
    collapsed, prev = [], None
    for ch in seq:
        if ch != prev:
            collapsed.append(ch)
        prev = ch
    return "".join(ch for ch in collapsed if ch != blank)

raw_seq_1 = ["-", "H", "H", "-", "E", "E", "L", "L", "-", "L", "O", "O", "-"]
raw_seq_2 = ["-", "H", "H", "E", "L", "L", "L", "O", "-"]  # Missing blank between double L!

print("=== Step 1: Energy-Based VAD (Threshold = 0.050 RMS) ===")
print(f"Total Frames (20ms each): {len(frame_rms)} | Speech Detected: {len(speech_frames)} frames (indices {speech_frames[0]}..{speech_frames[-1]})")
print(f"Compute Saved by Skipping Silence: {(1 - len(speech_frames)/len(frame_rms))*100:.1f}%\n")

print("=== Step 2: CTC Greedy Collapse Decoding ('-' = Blank Token) ===")
print(f"With Blank Separator : {''.join(raw_seq_1)}  -->  '{ctc_greedy_decode(raw_seq_1)}'  (Double 'L' preserved!)")
print(f"Without Blank Token  : {''.join(raw_seq_2)}      -->  '{ctc_greedy_decode(raw_seq_2)}'   (Double 'L' collapsed!)")
```

**যাচাইকৃত আউটপুট (Verified Output):**
```text
=== Step 1: Energy-Based VAD (Threshold = 0.050 RMS) ===
Total Frames (20ms each): 10 | Speech Detected: 6 frames (indices 2..7)
Compute Saved by Skipping Silence: 40.0%

=== Step 2: CTC Greedy Collapse Decoding ('-' = Blank Token) ===
With Blank Separator : -HH-EELL-LOO-  -->  'HELLO'  (Double 'L' preserved!)
Without Blank Token  : -HHELLLO-      -->  'HELO'   (Double 'L' collapsed!)
```

* **তুলনামূলক টেবিল (Edge Offline ASR Architectures):**

| আর্কিটেকচার | মডেল সাইজ (INT8) | ল্যাটেন্সি | হার্ডওয়্যার উপযোগিতা | সেরা ব্যবহার |
| :--- | :--- | :--- | :--- | :--- |
| **TinyML KWS (CNN + MFCC)** | 20 KB – 200 KB | < 20 ms | `ESP` মাইক্রোকন্ট্রোলার | ৫–২০টি ফিক্সড ভয়েস কমান্ড / Wake-Word |
| **Vosk / Sherpa-ONNX (Zipformer CTC)** | 30 MB – 60 MB | ~50 ms (Streaming) | Raspberry Pi / Android / Linux | রিয়েল-টাইম অফলাইন বাংলা-ইংরেজি ট্রান্সক্রিপশন |
| **Whisper Tiny / Small (Encoder-Decoder)** | 40 MB – 250 MB | 200 ms – 1.5 s | Laptop / Edge NPU / Phone | উচ্চ মানের বহুভাষিক (Multilingual) অফলাইন ASR |

* **Edge Cases ও Failure Modes:**
  1. **Cocktail Party Effect (কোলাহলপূর্ণ পরিবেশ):** ব্যাকগ্রাউন্ডে টিভি বা একাধিক মানুষ কথা বললে সাধারণ `Energy VAD` বিভ্রান্ত হয়ে সবকিছুকেই স্পিচ ভেবে নেয়। সমাধান: নিউরাল `VAD` (`Silero`) + ডুয়াল-মাইক **Acoustic Beamforming**।
  2. **Out-of-Vocabulary ও আঞ্চলিক উচ্চারণ:** বাংলা বা আঞ্চলিক শব্দ (যেমন কিশোরগঞ্জ বা সিলেটি টান) স্ট্যান্ডার্ড ডিকশনারিতে না থাকলে ভুল শব্দ আসে। সমাধান: `Subword BPE` টোকেনাইজার + লোকাল `Language Model` (KenLM) রিস্কোরিং।

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | ক্লাউড ভয়েস কোম্পানিগুলো চায় তোমার ঘরের সব অডিও তাদের সার্ভারে যাক (মডেল ট্রেনিং ও বিজ্ঞাপনের জন্য); কিন্তু ইউজার চায় দ্রুত সাড়া ও পারিবারিক গোপনীয়তা (`Privacy`)। |
| **Dominant Strategy** | **Local-First Edge ASR:** `VAD` ও `ASR` সম্পূর্ণ ডিভাইসের ভেতরেই অফলাইনে চালানো—ফলে ইন্টারনেট না থাকলেও কাজ করে, ল্যাটেন্সি শূন্য এবং কোনো অডিও ক্লাউডে যায় না। |
| **Red-Ocean / Exploitation Trap** | সস্তা "স্মার্ট স্পিকার" বা অ্যাপগুলো ২৪/৭ ব্যাকগ্রাউন্ড অডিও ক্লাউডে পাঠিয়ে ইউজারের ব্যক্তিগত কথোপকথন ডেটা হিসেবে বিক্রি করতে পারে। |
| **Second-Order Effects** | অফলাইন বাংলা `ASR` নিরক্ষর কৃষক, বয়স্ক মানুষ ও দৃষ্টিপ্রতিবন্ধীদের জন্য প্রযুক্তির দরজা খুলে দেয়—তারা টাইপ না করেই মুখে বলে সব সেবা নিতে পারবেন। |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

* **সৃষ্টিতত্ত্ব ও বিনয়:** মানুষের কণ্ঠনালী, জিহ্বা আর কান মিলে এক অসাধারণ জৈব যোগাযোগ ব্যবস্থা তৈরি হয়েছে। হাজারো আঞ্চলিক উচ্চারণ ও ফিসফাসও মানুষ মুহূর্তে বুঝে ফেলে—যা স্রষ্টার অনন্য নিদর্শন।
* **নৈতিক সীমারেখা (Red Lines):** কারো অনুমতি ছাড়া গোপনে `VAD + ASR` ডিভাইস বসিয়ে অন্যের ব্যক্তিগত কথোপকথন রেকর্ড বা ট্রান্সক্রাইব করা গুপ্তচরবৃত্তি (`তাজাসসুস`) এবং চরম অনৈতিক ও বেআইনি। সবসময় হার্ডওয়্যার মিউট সুইচ ও দৃশ্যমান `LED` ইন্ডিকেটর রাখা উচিত।
* **আত্মমূল্যায়ন প্রশ্ন:** আমি যখন কোনো ভয়েস-চালিত `ESP` বা `AI` প্রজেক্ট বানাই, তখন কি ইউজারের গোপনীয়তা (`Privacy-by-Design`) রক্ষা করার জন্য অফলাইন প্রসেসিংকে অগ্রাধিকার দিই?

## ৭. Ultra-Creativity & Cross-Domain Synthesis (জিনিয়াস সংযোগ)

* **Cross-Domain সংযোগ (`ESP` I2S মাইক + মোবাইল রিপেয়ার ও কৃষি):**
  * **হ্যান্ডস-ফ্রি `ESP` ল্যাব অ্যাসিস্ট্যান্ট:** ধরো তুমি মাদারবোর্ডে মাইক্রো-সোল্ডারিং করছ—দুই হাতেই সোল্ডারিং আয়রন ও টুইজার! তখন `ESP` + `I2S` মাইক্রোফোন (অফলাইন `VAD` দিয়ে জাগ্রত হয়ে) তোমার মুখে বলা "লাইট বাড়াও", "তাপমাত্রা কত?", বা "নোট সেভ করো" কমান্ড শুনে কাজ করে দেবে!
  * **অফলাইন বাংলা কৃষি ভয়েস হেল্পার:** গ্রামের কৃষক ইন্টারনেট ছাড়াই ছোট সৌরচালিত `Edge` বক্সে মুখে বলে ফসলের রোগের লক্ষণ জানালে অফলাইন `ASR + Tiny LLM` সাথে সাথে বাংলায় পরামর্শ শোনাবে।
* **"What If?" চ্যালেঞ্জ:** ধরো কারো কথা বলার সময় খুব বেশি বাতাস বইছে (যেমন মাঠে ড্রোন ওড়ানোর সময়)। তুমি কীভাবে অডিওর সাথে `Bone-Conduction` বা `ESP` অ্যাক্সেলেরোমিটার (গলার কম্পন) ফিউশন করে ঝড়ের মধ্যেও ১০০% নির্ভুল অফলাইন ভয়েস কমান্ড সিস্টেম বানাবে?

## ৮. Build-from-Scratch Challenge (হাতেকলমে প্রমাণ)

1. **Level 0–1 (৳০ ঘরোয়া এক্সপেরিমেন্ট ও Feynman Test):**
   * **৳০ গলার কম্পন (Voiced vs Unvoiced) পরীক্ষা:** হাতের দুটি আঙুল আলতো করে নিজের গলার সামনে রাখো। এবার বলো **"স্স্স্"** (`S`) এবং তারপর বলো **"জ্জ্জ্"** (`Z`)। খেয়াল করো—"স্স্স্" বলার সময় গলা কাঁপে না (হাই-ফ্রিকোয়েন্সি নয়েজ), কিন্তু "জ্জ্জ্" বলার সময় গলা স্পষ্ট কাঁপে (লো-ফ্রিকোয়েন্সি ফান্ডামেন্টাল)! `Mel-Spectrogram` ঠিক এই পার্থক্যটাই ছবির মতো দেখে অক্ষর চেনে।
   * **Feynman Test:** দোকানের ক্যাশিয়ারের গল্প দিয়ে একজন শিশুকে `VAD` এবং `CTC Blank Token` কেন লাগে তা ২ মিনিটে বোঝাও।
2. **Level 2–3 (Builder / Engineer):**
   * উপরের Python কোডে `raw_seq_3 = ["-", "B", "B", "O", "-", "O", "K", "K", "-"]` যোগ করে `ctc_greedy_decode` চালিয়ে `"BOOK"` আসে কি না যাচাই করো। এরপর একটি `ESP` বোর্ডে `INMP441 I2S` মাইক যুক্ত করে প্রতি `20 ms`-এ `RMS Energy` প্রিন্ট করে নিজের `VAD` বানাও।
3. **PhD+ (Research & Invention):**
   * `CTC Greedy Decoding` বনাম `CTC Beam Search + KenLM` ডিকোডিং-এর `WER` (Word Error Rate) ও `RAM` খরচের তুলনা করে বাংলা ভাষার জন্য একটি `< 50 MB` স্ট্রিমিং অফলাইন `ASR` পাইপলাইন ডিজাইন করো।

## ৯. নিজেকে যাচাই করো (Self-Check Questions)

**প্রশ্ন ১:** আমাদের সিমুলেশনে `CTC` সিকোয়েন্সে দুটি `"L"`-এর মাঝে Blank টোকেন (`-`) না থাকায় `"--HHELLLO-"` ডিকোড হয়ে কী হলো?
<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>

এটি কলাপ্স হয়ে `"HELO"` হয়ে গেল! কারণ `CTC`-তে পরপর একই অক্ষরগুলো একত্র হয়ে যায়, তাই ডাবল অক্ষর (`LL`, `OO`) আলাদা রাখতে মাঝে অন্তত একটি Blank (`-`) টোকেন থাকা বাধ্যতামূলক।
</details>

**প্রশ্ন ২:** অফলাইন ভয়েস ডিভাইসে `ASR` মডেলের আগে `VAD` বসানো হয় কেন?
<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>

কারণ বেশিরভাগ সময়ই পরিবেশে মানুষ কথা বলে না। হালকা `VAD` নীরব ফ্রেমগুলো বাদ দিয়ে দেয় (আমাদের সিমুলেশনে ৪০% হিসাব বেঁচেছে, বাস্তবে ৮০–৯০% পর্যন্ত), ফলে `CPU` ও ব্যাটারি ব্যাপকভাবে বাঁচে।
</details>

**প্রশ্ন ৩:** কাঁচা `FFT` ফ্রিকোয়েন্সির বদলে `Mel-Spectrogram` ব্যবহার করা হয় কেন?
<details>
<summary>উত্তর দেখতে ক্লিক করো</summary>

মানুষের কান লগারিদমিকভাবে শোনে—কম ফ্রিকোয়েন্সিতে সূক্ষ্ম পার্থক্য ধরে কিন্তু বেশি ফ্রিকোয়েন্সিতে কম সংবেদনশীল। `Mel Scale` মানুষের কানের এই বৈশিষ্ট্য অনুকরণ করে `AI`-কে আরও ভালোভাবে কথা চিনতে সাহায্য করে।
</details>

## ১০. Mastery Checklist ও নেভিগেশন

- [ ] `Feynman Test` পাস করেছি (ক্যাশিয়ার ও Blank টোকেনের গল্প দিয়ে `VAD` ও `CTC` বোঝাতে পারি)।
- [ ] `VAD`, `Mel-Spectrogram / MFCC` এবং `CTC Collapse Decoding` বুঝেছি।
- [ ] Python সিমুলেশন চালিয়ে `40%` VAD সেভিংস ও `"HELLO"` বনাম `"HELO"` পার্থক্য যাচাই করেছি।
- [ ] `Game Theory`, `Privacy-by-Design` নৈতিকতা এবং ৳০ গলার কম্পন পরীক্ষা সম্পন্ন করেছি।

| পূর্ববর্তী অধ্যায় | মূল সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 19: ISP Pipeline, Bayer RAW, HDR ও Low-Light](../19-isp-pipeline-bayer-raw-hdr-and-low-light-edge-vision/lesson-19-isp-pipeline-bayer-raw-hdr-and-low-light-edge-vision.md) | [Part-00-Master-Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | `আসছে (Lesson 21)` |
