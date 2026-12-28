# Lesson 15: On-Device Continual Learning, Acoustic Beamforming ও Ultrasonic Edge AI — মেশিন ভাঙার আগেই শব্দ শুনে ত্রুটি ধরা এবং ESP ডিভাইসের মাঠে বসেই শেখার বিজ্ঞান

> **এক লাইনের মূল কথা:** এই অধ্যায়টি শেষ করলে তুমি বুঝতে পারবে কীভাবে একাধিক মাইক্রোফোনের অ্যারে দিয়ে শব্দের দিক ম্যাপ করা হয় (**Acoustic Beamforming**), মানুষের কানের অশ্রাব্য `Ultrasonic` কম্পন শুনে মোটর বা পাম্প ভাঙার কয়েক সপ্তাহ আগেই ত্রুটি ধরা হয়, এবং ইন্টারনেট ছাড়াই `ESP` এজ ডিভাইস কীভাবে **On-Device Continual Learning** দিয়ে নতুন পরিবেশ শিখে নেয়।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-16-Applied-AI-Vision-Edge` |
| **Difficulty Tier** | `Level 0: Kids -> Level 3: Engineer / PhD+` |
| **আনুমানিক সময়** | `৫৫ মিনিট পড়া + ৭৫ মিনিট Build Challenge` |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 04: Wake-Word ও Anomaly Detection (ESP)](../04-audio-and-sensor-ai/lesson-04-voice-wake-word-and-anomaly-detection-on-esp.md), [Lesson 14: Multispectral Vision ও mmWave Radar Edge AI](../14-multispectral-hyperspectral-radar-and-mmwave-edge-perception/lesson-14-multispectral-hyperspectral-radar-and-mmwave-edge-perception.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-03-Core-Science`, `Part-07-PCB-and-Embedded`, `Part-15-AI-Math-and-Deep-Learning` |
| **Audio / Visual লিংক** | [Lesson 15 প্লেইন-টেক্সট অডিও স্ক্রিপ্ট](lesson-15-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** একটি বড় কারখানায় বা সেচ পাম্পের ঘরে ৫০টি মোটর একসাথে ভীষণ শব্দ করে ঘুরছে। হঠাৎ একটি মোটরের বিয়ারিংয়ের ভেতর চুলের চেয়েও সূক্ষ্ম ফাটল ধরল। খালি চোখে কিছুই দেখা যাচ্ছে না, এমনকি মানুষের কানও ওই বিকট শব্দের ভেতর কোনো পার্থক্য ধরতে পারছে না—কিন্তু ২ সপ্তাহ পর বিয়ারিংটি ভেঙে পুরো পাম্প জ্বলে যাবে! আবার ধরো তুমি গ্রামে একটি `ESP` এআই সেন্সর বসালে, কিন্তু বর্ষাকালে বৃষ্টির নতুন শব্দের কারণে সেটি বারবার মিথ্যা অ্যালার্ম (`False Positive`) দিচ্ছে। প্রশ্ন হলো: **কীভাবে একটি "শব্দের ক্যামেরা" (`Acoustic Camera`) ৫০টি মোটরের ভিড়েও ঠিক কোন স্ক্রু বা বিয়ারিং থেকে অদৃশ্য আল্ট্রাসনিক শব্দ আসছে তা আঙুল দিয়ে দেখিয়ে দিতে পারে? আর ইন্টারনেট বা ক্লাউড ছাড়াই `ESP` ডিভাইসটি কীভাবে বর্ষার নতুন শব্দটা মাঠে বসেই শিখে নিজেকে ঠিক করে নেবে?**
* **প্রচলিত ভুল ধারণা (Common Myth):** অনেকেই মনে করেন, `Edge AI` মডেল একবার ফ্যাক্টরি বা ল্যাপটপে ট্রেন করে `ESP`-এ ফ্ল্যাশ করে দিলে আর কখনো বদলায় না (`Frozen Model`), আর শব্দ দিয়ে কেবল মানুষের কথা (`Speech`) বোঝা যায়, মেশিনের অভ্যন্তরীণ ক্ষয় নয়। বাস্তবে মেশিনের বিয়ারিং ক্ষয় বা গ্যাস লিক হলে প্রথমে `20 kHz – 80 kHz` রেঞ্জে **Ultrasonic** সংকেত তৈরি হয়—যা মানুষের কান শোনে না কিন্তু সস্তা `MEMS` মাইক্রোফোন ও `Edge AI` কয়েক সপ্তাহ আগেই ধরে ফেলে! আর **On-Device Continual Learning** দিয়ে `ESP` নিজেই নতুন পরিবেশের সাথে মানিয়ে নিতে পারে।

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):**
  তুমি চোখ বন্ধ করে দাঁড়িয়ে থাকলে তোমার ডান পাশে কেউ তালি দিলে তুমি সাথে সাথে বুঝে যাও শব্দটা ডান দিক থেকে এসেছে! কীভাবে? কারণ শব্দটা তোমার **ডান কানে** এক সেকেন্ডের কয়েক হাজার ভাগের এক ভাগ আগে পৌঁছেছে, আর **বাম কানে** একটু পরে! এই ছোট্ট সময়ের পার্থক্য (`Time Difference of Arrival`) মাপাকেই প্রকৌশলে বলে **Acoustic Beamforming**। ২টি কানের বদলে ১৬টি ছোট্ট মাইক্রোফোন বসালে কম্পিউটার শব্দের একদম নিখুঁত রঙিন ছবি (`Acoustic Camera`) এঁকে ফেলতে পারে!
  আর **On-Device Continual Learning** হলো এমন এক ছাত্রের মতো, যে নতুন অঙ্ক শিখতে গিয়ে আগের নামতা ভুলে যায় না (`Catastrophic Forgetting` ঠেকানো)। সে তার নোটবুকের পেছনে পুরোনো অঙ্কের ২–৩টা উদাহরণ রেখে দেয় (`Replay Buffer`), যাতে নতুন বৃষ্টির শব্দ শিখতে গিয়ে মোটরের বিপদের শব্দ ভুলে না যায়!
* **Mentor / Parent Read-Aloud Script:**
  > "চোখ বন্ধ করে বলো তো, ঘরের কোন কোনা থেকে আমি হাততালি দিচ্ছি? বাহ! তুমি না দেখেই বলে দিলে! আমাদের দুটি কান যেমন শব্দের সময় মেপে দিক বলে দেয়, তেমনি রোবট আর `ESP` চিপও কয়েকটি ছোট্ট মাইক্রোফোন দিয়ে শব্দ দিয়েই দেখতে পারে। এমনকি মেশিনের ভেতরে যখন ছোট্ট ঘর্ষণ শুরু হয়, মানুষের কান শোনার আগেই রোবট তা শুনে সাবধান করে দেয়!"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

1. **Delay-and-Sum Beamforming (শব্দের দূরবীন):**
   বাতাসে শব্দের গতি $c \approx 343\text{ m/s}$। দুটি মাইক্রোফোনের দূরত্ব $d$ হলে এবং শব্দ $\theta$ কোণ থেকে এলে, দ্বিতীয় মাইক্রোফোনে শব্দ পৌঁছাতে বাড়তি সময় লাগে $\Delta t = \frac{d \sin\theta}{c}$। সফটওয়্যারে প্রথম মাইক্রোফোনের সিগন্যালকে ঠিক $\Delta t$ সময় পিছিয়ে দুটোকে যোগ করলে কেবল $\theta$ দিকের শব্দটি দ্বিগুণ শক্তিশালী হয়ে ওঠে (`Constructive Interference`), আর অন্য সব দিকের কোলাহল কাটাকাটি হয়ে কমে যায়!
2. **Ultrasonic Predictive Maintenance (ভাঙার আগেই সংকেত):**
   একটি বিয়ারিং বা হাই-ভোল্টেজ ইনসুলেটর খারাপ হলে প্রথমে মানুষের শ্রাব্য সীমার (`20 Hz – 20 kHz`) ওপরে **Ultrasonic** (`25 kHz – 100 kHz`) সূক্ষ্ম ঘর্ষণ ও আর্কিং তৈরি হয়। সাধারণ `FFT` বা `MFCC` দিয়ে এই হাই-ফ্রিকোয়েন্সি এনার্জি স্পাইক মাপা যায়, এমনকি আশেপাশে প্রচণ্ড মানুষের কথাবার্তা বা ট্রাকের হর্ন থাকলেও (কারণ মানুষের শব্দ `< 8 kHz`)!
3. **Catastrophic Forgetting ও Tiny Replay Buffer (মাঠে বসেই শেখা):**
   একটি ছোট `Neural Network`-কে শুধু নতুন ডেটা (যেমন বর্ষার শব্দ) দিয়ে `Gradient Descent` করলে সেটি পুরোনো ওয়েটগুলো মুছে ফেলে—যাকে **Catastrophic Forgetting** বলে। `ESP`-এর সীমিত `SRAM`-এ এর সমাধান হলো: মূল `Backbone` লেয়ারগুলো `Frozen` রাখা এবং কেবল শেষের ছোট্ট `Classifier Head`-কে নতুন ডেটা + কয়েকটি সংরক্ষিত পুরোনো উদাহরণ (`Tiny Replay Buffer`) মিলিয়ে আপডেট করা (`Online Last-Layer Adaptation`)।

```mermaid
flowchart LR
    M["MEMS Microphone Array (4-16 Mics)"] --> BF["Delay-and-Sum Beamforming (শব্দের দিক ও দূরত্ব নির্ণয়)"]
    BF --> US["Ultrasonic FFT / Spectrogram (20-80 kHz ত্রুটি শনাক্ত)"]
    US --> CL["On-Device Continual Learning (Frozen Backbone + Tiny Replay Buffer)"]
    CL --> OUT["ESP Predictive Alert (ভাঙার ২ সপ্তাহ আগেই সতর্কবার্তা)"]
    OUT -- "মানুষের ফিডব্যাক (True/False Alarm)" --> CL
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

### ক) Acoustic Beamforming সমীকরণ (Time Delay ও Array Steering)
$M$টি মাইক্রোফোনের লিনিয়ার অ্যারেতে (দূরত্ব $d$), $\theta$ কোণের দিকে ফোকাস করা `Delay-and-Sum Beamformer`-এর আউটপুট:

$$y(t, \theta) = \frac{1}{M} \sum_{m=0}^{M-1} x_m\!\left(t - m\,\frac{d \sin\theta}{c}\right)$$

যে কোণ $\theta^*$ এর জন্য আউটপুট পাওয়ার $P(\theta) = \sum_t |y(t, \theta)|^2$ সর্বোচ্চ হয়, শব্দ ঠিক সেই দিক থেকেই আসছে! (স্পেশাল অ্যালিয়াসিং এড়াতে $d \le \frac{\lambda_{\min}}{2} = \frac{c}{2 f_{\max}}$ হতে হয়।)

### খ) On-Device Continual Learning (Regularized Loss — EWC ধারণা)
পুরোনো জ্ঞান না ভুলে নতুন টাস্ক শেখার জন্য `Elastic Weight Consolidation (EWC)`-এর লস ফাংশন:

$$\mathcal{L}(\theta) = \mathcal{L}_{\text{new}}(\theta) + \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta_{A,i}^*)^2$$

যেখানে $\theta_{A,i}^*$ হলো পুরোনো টাস্কের সেরা ওয়েট এবং $F_i$ (`Fisher Information`) বলে দেয় ওই ওয়েটটি পুরোনো জ্ঞানের জন্য কতটা গুরুত্বপূর্ণ। গুরুত্বপূর্ণ ওয়েটকে সহজে বদলাতে দেওয়া হয় না!

### গ) তুলনামূলক সারণি: ইন্ডাস্ট্রিয়াল ও এগ্রি-টেক Predictive Maintenance সেন্সর

| সেন্সিং পদ্ধতি | ত্রুটি ধরার আগাম সময় | আশেপাশের কোলাহলে টিকে থাকা | হার্ডওয়্যার খরচ | `ESP`-এ চালানো সম্ভব? |
| :--- | :--- | :--- | :--- | :--- |
| **তাপমাত্রা (Thermal / NTC)** | কয়েক ঘণ্টা আগে (অনেক দেরি) | ভালো | খুব কম | হ্যাঁ |
| **সাধারণ অডিও (`< 20 kHz`)** | ১–৩ দিন আগে | দুর্বল (অন্য শব্দে বিভ্রান্ত হয়) | খুব কম | হ্যাঁ |
| **কম্পন (`MEMS Accelerometer`)** | ১–২ সপ্তাহ আগে | খুব ভালো (সরাসরি মেশিনে লাগাতে হয়) | কম | হ্যাঁ (`I2C/SPI`) |
| **Ultrasonic + Beamforming** | ২–৪ সপ্তাহ আগে (দূর থেকেই!) | অসাধারণ (মানুষের শব্দ `< 8 kHz` ফিল্টার হয়) | মাঝারি (`MEMS Mic Array`) | হ্যাঁ (`I2S TDM / DSP`) |

### ঘ) কোড উদাহরণ: Python-এ `Delay-and-Sum Beamforming` ও `Online Anomaly Adaptation`

```python
import math

def estimate_sound_angle(mic_signals: list[list[float]], sample_rate: float, mic_spacing_m: float, c: float = 343.0):
    """
    ২ বা ততোধিক মাইক্রোফোনের সিগন্যাল থেকে Delay-and-Sum Beamforming দিয়ে
    শব্দের উৎস কোন কোণে (-60° থেকে +60°) আছে তা নির্ণয় করে।
    """
    num_mics = len(mic_signals)
    n_samples = len(mic_signals[0])
    best_angle, best_power = 0.0, -1.0

    for deg in range(-60, 61, 5):
        theta = math.radians(deg)
        delay_sec = (mic_spacing_m * math.sin(theta)) / c
        delay_samples = int(round(delay_sec * sample_rate))

        power = 0.0
        for t in range(20, n_samples - 20):
            s = 0.0
            for m in range(num_mics):
                idx = t - m * delay_samples
                if 0 <= idx < n_samples:
                    s += mic_signals[m][idx]
            s /= num_mics
            power += s * s
        if power > best_power:
            best_power = power
            best_angle = deg
    return best_angle, best_power

# --- সিমুলেশন: +30° কোণ থেকে 4 kHz বিয়ারিং সিগন্যাল আসছে ---
fs = 48000.0
d = 0.08  # ৮ সেমি দূরে দুটি মাইক্রোফোন
true_deg = 30.0
true_delay = (d * math.sin(math.radians(true_deg))) / 343.0

N = 200
mic0 = [math.sin(2 * math.pi * 4000 * (t / fs)) for t in range(N)]
mic1 = [math.sin(2 * math.pi * 4000 * ((t / fs) - true_delay)) for t in range(N)]

est_deg, pwr = estimate_sound_angle([mic0, mic1], fs, d)
print(f"আসল কোণ: {true_deg}° | Beamformer শনাক্ত কোণ: {est_deg}° (Power={pwr:.2f})")
```

### ঙ) Edge Cases ও Failure Modes
1. **Spatial Aliasing (ভুল দিক দেখানো):** দুটি মাইক্রোফোনের দূরত্ব $d$ যদি অর্ধ-তরঙ্গদৈর্ঘ্যের চেয়ে বড় হয়, তবে অ্যারে আসল দিকের পাশাপাশি "ভুয়া দিক" (`Grating Lobes`) দেখাতে শুরু করে। তাই আল্ট্রাসনিক ক্যামেরায় মাইক্রোফোনগুলো স্পাইরাল প্যাটার্নে খুব কাছাকাছি বসানো হয়।
2. **Echo / Reverberation:** বদ্ধ পাকা ঘরে দেয়াল থেকে শব্দ প্রতিফলিত হয়ে `Beamformer`-কে বিভ্রান্ত করতে পারে—সমাধান হলো `GCC-PHAT` (Phase Transform) অ্যালগরিদম ব্যবহার করা।
3. **Concept Drift ও Silent Poisoning:** মাঠে বসে `ESP` যদি ভুলবশত আসল বিয়ারিং ভাঙার শব্দকেই "স্বাভাবিক নতুন পরিবেশ" হিসেবে শিখে নেয়, তবে আর কখনো অ্যালার্ম দেবে না! তাই **Unsupervised Continual Update**-এ সবসময় একটি শক্ত `Safety Boundary` ও মানুষের অনুমোদন (`Human-in-the-Loop`) রাখতে হয়।

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | `Factory / Farm Owner` (মেশিন হঠাৎ বন্ধ হলে বিশাল ক্ষতি ঠেকাতে চায়), `Repair Technician` (সহজে ত্রুটি খুঁজে পেতে চায়), এবং `Sensor Vendor` (ক্লাউড সাবস্ক্রিপশন বিক্রি করতে চায়)। |
| **Dominant Strategy** | `Edge-First Predictive Maintenance`: ইন্টারনেট ছাড়াই `ESP`-এ লোকাল `Ultrasonic` ও `Continual Learning` চালানো—এতে ডেটা খরচ শূন্য এবং মেশিন ভাঙার আগেই স্বল্প খরচে বিয়ারিং বদলানো যায়। |
| **Red-Ocean / Exploitation Trap** | "ভাঙলে ঠিক করব" (`Run-to-Failure`) মানসিকতা—একটি ৩০০ টাকার বিয়ারিং সময়মতো না বদলানোয় পুরো ৫০,০০০ টাকার সেচ-পাম্প বা ফ্যাক্টরি লাইন বন্ধ হয়ে যাওয়া। |
| **Second-Order Effects** | কম দামের `ESP` অ্যাকুস্টিক সেন্সর চালু হলে বাংলাদেশের ক্ষুদ্র গার্মেন্টস, রাইস মিল ও সেচ-পাম্পগুলোতে জ্বালানি অপচয় ও আকস্মিক দুর্ঘটনা নাটকীয়ভাবে কমে যাবে। |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

* **সৃষ্টিতত্ত্ব ও বিনয়:** বাদুড় আর ডলফিন কোনো `GPU` ছাড়াই কোটি বছর ধরে **Ultrasonic Echolocation** দিয়ে ঘুটঘুটে অন্ধকারেও মশার ডানার কাঁপুনি শনাক্ত করে! প্রকৃতির এই সূক্ষ্ম নকশা আমাদের বিনয় ও গবেষণার প্রেরণা দেয়।
* **নৈতিক সীমারেখা (Red Lines):** `Acoustic Beamforming` ও মাইক্রোফোন অ্যারে কেবল মেশিন ডায়াগনস্টিকস, গ্যাস লিক খোঁজা বা বন্যপ্রাণী সংরক্ষণের কাজে ব্যবহার করা ন্যায়সঙ্গত। মানুষের ব্যক্তিগত কথোপকথনে গোপনে আড়ি পাতা (`Eavesdropping`) সম্পূর্ণ অনৈতিক ও আইনত অপরাধ—তাই ইন্ডাস্ট্রিয়াল `ESP` সেন্সরে হার্ডওয়্যার `High-Pass Filter (> 20 kHz)` রাখলে মানুষের কণ্ঠস্বর কখনোই রেকর্ড হয় না (`Privacy-by-Physics`)!
* **আত্মমূল্যায়ন প্রশ্ন:** আমি যখন কোনো অডিও বা ভিশন `Edge AI` ডিভাইস বানাই, তখন কি আমি `Privacy-by-Physics` (যেমন মানুষের কণ্ঠ ফিল্টার করে ফেলা) ডিজাইন করি যাতে অনিচ্ছাকৃতভাবেও কারও গোপনীয়তা নষ্ট না হয়?

## ৭. Ultra-Creativity & Cross-Domain Synthesis (জিনিয়াস সংযোগ)

* **Cross-Domain সংযোগ:** জ্যোতির্বিজ্ঞানের **Radio Telescope Array** (যেমন ব্ল্যাক হোলের প্রথম ছবি তোলা `Event Horizon Telescope`) আর একটি ফ্যাক্টরির **Acoustic Camera** হুবহু একই গণিত (`Interferometry / Beamforming`) ব্যবহার করে—একটি আলোর তরঙ্গের সময়ের পার্থক্য মাপে, আরেকটি শব্দের!
* **"What If?" চ্যালেঞ্জ:** ধরো তুমি একটি গ্রাম্য রাইস মিল বা গভীর নলকূপের পাম্পের জন্য `ESP` + ২টি সস্তা `MEMS` মাইক্রোফোন দিয়ে এমন একটি সোলার মনিটর বানাতে চাও যা মানুষের কথা রেকর্ড না করেই (`> 20 kHz`) শুধু বিয়ারিংয়ের ঘর্ষণ শুনে মালিকের ফোনে অ্যালার্ট দেবে। বর্ষার বৃষ্টির শব্দকে আলাদা করতে তুমি এর `Continual Learning` বাটনটি কীভাবে ডিজাইন করবে?

## ৮. Build-from-Scratch Challenge (হাতেকলমে প্রমাণ)

1. **Level 0–1 (৳০ ঘরোয়া এক্সপেরিমেন্ট ও Feynman Test):**
   - **৳০ দুটি কানের Beamforming টেস্ট:** একজন বন্ধুকে চোখ বেঁধে চেয়ারে বসাও। তুমি তার ডান, বাম, সামনে ও পেছনে দাঁড়িয়ে আঙুল দিয়ে টোকা দাও—সে একদম ঠিক বলে দেবে ডান না বাম! এবার তাকে বলো একটি কান হাত দিয়ে চেপে ধরে রাখতে, আর আবার পরীক্ষা করো—দেখবে দিক চেনা হঠাৎ কঠিন হয়ে গেছে! কারণ ১টি মাইক্রোফোনে সময়ের পার্থক্য ($\Delta t$) মাপা যায় না। এবার ৫ বছরের শিশুকে ৩ বাক্যে বোঝাও কেন শব্দের দিক জানতে অন্তত ২টি কান বা মাইক্রোফোন লাগে।
2. **Level 2–3 (Builder / Engineer):**
   - উপরের `estimate_sound_angle` Python কোডটি রান করো। এরপর `true_deg = -45.0` এবং `4`টি মাইক্রোফোন (`mic0` থেকে `mic3`) দিয়ে পরীক্ষা করে দেখো মাইক্রোফোন বাড়ালে `Beamforming`-এর দিক নির্ণয় কতটা নিখুঁত হয়।
3. **PhD+ (Research & Invention):**
   - `ESP`-এর মতো `512 KB SRAM` ডিভাইসে **Online Last-Layer Adaptation** বনাম **Tiny Replay Buffer** নিয়ে একটি ১-পৃষ্ঠার আর্কিটেকচার নোট লেখো: কীভাবে `INT8` কোয়ান্টাইজড ফিচার ভেক্টর সংরক্ষণ করে মাত্র `4 KB RAM`-এ `Catastrophic Forgetting` ঠেকানো যায়।

## ৯. নিজেকে যাচাই করার প্রশ্ন (Self-Check Questions)

1. `Acoustic Beamforming`-এ মাইক্রোফোনের সংখ্যা ২টি থেকে ৮টি করলে শব্দের দিক শনাক্তকরণে কী সুবিধা হয়?
2. কারখানার বিকট শব্দের ভেতরও `Ultrasonic (> 20 kHz)` সেন্সর কেন মানুষের কণ্ঠস্বর ছাড়াই মেশিনের বিয়ারিং ত্রুটি ধরতে পারে?
3. **Catastrophic Forgetting** কী এবং `On-Device Continual Learning`-এ একটি ছোট `Replay Buffer` কীভাবে এটি ঠেকায়?

## ১০. Mastery Checklist ও নেভিগেশন

- [ ] `Feynman Test` পাস করেছি (৫ বছরের শিশুকে `Beamforming`, `Ultrasonic` ও `Continual Learning` বোঝাতে পারি)।
- [ ] `Delay-and-Sum` সমীকরণ, `Spatial Aliasing` ও `Concept Drift Failure Mode` বুঝেছি।
- [ ] `Game Theory` ও `Privacy-by-Physics` নৈতিক সীমারেখা বিশ্লেষণ করেছি।
- [ ] **Build-from-Scratch Challenge** (৳০ কান-পরীক্ষা + Python `Beamformer` কোড) সম্পন্ন করেছি।

| পূর্ববর্তী অধ্যায় | মূল সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 14: Multispectral Vision ও mmWave Radar Edge AI](../14-multispectral-hyperspectral-radar-and-mmwave-edge-perception/lesson-14-multispectral-hyperspectral-radar-and-mmwave-edge-perception.md) | [Part-00-Master-Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | `Lesson 16 (আসছে)` |
