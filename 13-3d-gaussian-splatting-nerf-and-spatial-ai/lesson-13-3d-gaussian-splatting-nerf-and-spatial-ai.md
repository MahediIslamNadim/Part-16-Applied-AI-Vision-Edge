# Lesson 13: 3D Gaussian Splatting, NeRF ও Spatial AI — কয়েকটা সাধারণ ছবি থেকে ফটোরিয়েলিস্টিক 3D দুনিয়া তৈরির বিজ্ঞান

> **এক লাইনের মূল কথা:** এই অধ্যায়টি শেষ করলে তুমি বুঝতে পারবে কীভাবে সাধারণ স্মার্টফোন বা ড্রোনের কয়েকটি 2D ছবি থেকে AI মুহূর্তেই একটি জীবন্ত, ফটোরিয়েলিস্টিক 3D দৃশ্য তৈরি করে—NeRF-এর তুলনায় 3D Gaussian Splatting (3DGS) কেন ১০০ গুণ দ্রুত এবং কীভাবে তা রোবোটিক্স, ডিজিটাল টুইন ও Spatial AI বদলে দিচ্ছে।

| মেটাডেটা | বিবরণ |
| :--- | :--- |
| **Repo Part** | `Part-16-Applied-AI-Vision-Edge` |
| **Difficulty Tier** | `Level 0: Kids -> Level 3: Engineer / PhD+` |
| **আনুমানিক সময়** | `৫০ মিনিট পড়া + ৭০ মিনিট Build & Simulation Challenge` |
| **পূর্বশর্ত (Prerequisites)** | [Lesson 08: Stereo Depth ও Optical Flow](../08-depth-thermal-and-optical-flow/lesson-08-stereo-depth-thermal-vision-optical-flow-and-edge-safety.md), [Lesson 10: Visual SLAM ও Field Edge AI](../10-field-deployment-vslam-and-federated-edge/lesson-10-visual-slam-federated-learning-and-field-ready-esp-edge-ai.md), [Lesson 12: Event Cameras ও Edge Compilers](../12-neuromorphic-vision-event-cameras-and-tiny-world-models/lesson-12-neuromorphic-vision-event-cameras-and-edge-ai-compiler.md) |
| **সংশ্লিষ্ট অন্যান্য Part** | `Part-02-Thinking-Logic-Math`, `Part-04-Faith-Ethics-Character`, `Part-05-Game-Theory-and-World`, `Part-11-Drones-and-Aerodynamics`, `Part-17-CAD-and-Product-Design` |
| **Audio / Visual লিংক** | [Lesson 13 অডিও স্ক্রিপ্ট (Plain-Text বাংলা)](lesson-13-audio-script.txt) |

## ১. The Hook (বাস্তব ধাঁধা বা কৌতূহলের প্রশ্ন)

* **দৃশ্যপট / প্রশ্ন:** ধরো তুমি তোমার সাধারণ স্মার্টফোন দিয়ে তোমার ঘরের, একটি ঐতিহাসিক মসজিদের, বা ড্রোন দিয়ে তোমার পুরো কৃষি খামারের চারপাশ ঘুরে ৩০ সেকেন্ডের একটি ভিডিও করলে। আগে এরকম একটি ফটোরিয়েলিস্টিক 3D মডেল বানাতে দক্ষ 3D আর্টিস্টদের সপ্তাহের পর সপ্তাহ লাগত এবং কাচের গ্লাস, পানির ঢেউ বা গাছের পাতার মতো সূক্ষ্ম জিনিস একদম খেলনার মতো লাগত। অথচ আজ **3D Gaussian Splatting (3DGS)** দিয়ে সেই সাধারণ ভিডিও থেকেই কয়েক মিনিটে এমন নিখুঁত 3D দুনিয়া তৈরি হচ্ছে যে তুমি ক্যামেরা ঘুরিয়ে যেকোনো কোণ থেকে তাকালে আসল বাস্তব ভিডিওর সাথে পার্থক্যই করতে পারবে না—তাও আবার প্রতি সেকেন্ডে ১০০+ ফ্রেম (100+ FPS) গতিতে! এটা কীভাবে সম্ভব?
* **প্রচলিত ভুল ধারণা (Common Myth):** অনেকেই মনে করেন 3D গ্রাফিক্স মানেই কেবল লাখ লাখ ছোট ত্রিভুজ (**Polygon Mesh**) দিয়ে কাঠামো বানানো, অথবা 3D স্ক্যান করতে অবশ্যই ব্যয়বহুল LiDAR স্ক্যানার লাগে। আসলে **NeRF** ও **3D Gaussian Splatting** ত্রিভুজের বদলে আলোর রঙ ও ঘনত্বের গাণিতিক মেঘ ব্যবহার করে—তাই সাধারণ একটি ক্যামেরার ছবি থেকেই কাচের প্রতিফলন ও গাছের সূক্ষ্ম পাতা অবিশ্বাস্য বাস্তবভাবে ফুটিয়ে তোলা যায়!

## ২. ELI5 ও Read-Aloud Layer (৫ বছরের শিশু ও একদম নতুনদের জন্য)

* **সহজ গল্প / উপমা (Analogy):** মনে করো তুমি একটা বাগানের 3D ভাস্কর্য বানাবে।
  - **Polygon Mesh (পুরনো পদ্ধতি):** শক্ত কাগজ কেটে হাজার হাজার ছোট ত্রিভুজ আঠা দিয়ে জুড়ে গাছের পাতা বানানো—অনেক কষ্ট আর পাতার কিনারা খসখসে লাগে।
  - **NeRF:** একটি জাদুর ডায়েরি (Neural Network), যাকে তুমি বাতাসের প্রতিটি বিন্দুতে গিয়ে জিজ্ঞেস করো "এই জায়গায় কী রঙ আছে আর কতটা ঘন?" সে প্রতিবার হিসাব করে উত্তর দেয়—অনেক নিখুঁত, কিন্তু জিজ্ঞেস করতে করতে অনেক সময় লেগে যায়!
  - **3D Gaussian Splatting:** লাখ লাখ ছোট ছোট রঙিন, নরম, অর্ধ-স্বচ্ছ **সাবানের বুদবুদ বা রঙের ছিটা (3D Gaussians)** শূন্যে সাজিয়ে রাখা! কোনোটা লম্বাটে, কোনোটা গোল, কোনোটা গাঢ় সবুজ, কোনোটা হালকা স্বচ্ছ। দূর থেকে তাকালে এই লাখো রঙিন মেঘ একসাথে মিশে একদম আসল বাগানের মতো দেখায়, আর কম্পিউটার এক নিমিষে (100 FPS) এগুলো স্ক্রিনে এঁকে ফেলতে পারে!
* **Mentor / Parent Read-Aloud Script:**
  > "তুমি কি কখনো খুব কাছ থেকে রঙিন পেন্টিং দেখেছো যেখানে শুধু হাজার হাজার ছোট রঙের ফোঁটা দেওয়া, কিন্তু একটু দূরে সরে তাকালেই পুরোটা একদম আসল ছবির মতো দেখায়? 3D Gaussian Splatting ঠিক ওই রঙের ফোঁটাগুলোকে শূন্যে ভাসিয়ে পুরো একটা 3D ঘর বানিয়ে ফেলে!"

## ৩. First Principles Breakdown (গোড়া থেকে যুক্তি ও মূল কাঠামো)

কয়েকটি 2D ছবি থেকে 3D দৃশ্য তৈরির সম্পূর্ণ প্রক্রিয়াটি ৪টি মৌলিক ধাপে কাজ করে:

1. **Structure from Motion (SfM — ক্যামেরা কোথায় ছিল তা বের করা):**
   প্রথমে `COLMAP`-এর মতো অ্যালগরিদম তোমার তোলা ৫০–১০০টি ছবির মধ্যে একই বস্তুর কোণাগুলো (Features) মেলায়। দুটি ছবিতে একই বস্তু কতটা সরে গেছে (**Parallax**) তা থেকে ত্রিকোণমিতি কষে প্রতিটি ছবির ক্যামেরার 3D অবস্থান $(x, y, z)$, ঘূর্ণন এবং একটি প্রাথমিক **Sparse Point Cloud** বের করে।
2. **NeRF (Implicit) বনাম 3D Gaussian Splatting (Explicit):**
   - **NeRF (2020):** পুরো 3D দৃশ্যটি একটি Neural Network-এর ওয়েটের ভেতর লুকানো থাকে। একটি পিক্সেল আঁকতে ক্যামেরা থেকে রশ্মি ছুড়ে ১০০ বার নেটওয়ার্ককে কল করতে হয়—ফলে রেন্ডারিং খুব ধীর।
   - **3D Gaussian Splatting (2023–2026):** কোনো গভীর নিউরাল নেটওয়ার্ক নেই! প্রতিটি 3D বিন্দু হলো একটি **3D Gaussian Ellipsoid**, যার ৫টি স্পষ্ট গুণ আছে:
     1. অবস্থান $\mu \in \mathbb{R}^3$
     2. আকার ও ঘূর্ণন (3D Covariance Matrix $\Sigma$)
     3. স্বচ্ছতা বা Opacity ($\alpha \in [0, 1]$)
     4. রঙ (View-dependent **Spherical Harmonics**, যাতে কোণ বদলালে ধাতু বা কাচের চকচকে ভাবও ঠিকঠাক বদলায়!)
3. **Differentiable Rasterization (ছবি মিলিয়ে ভুল সংশোধন):**
   শুরুতে Sparse Point Cloud থেকে লাখখানেক Gaussian তৈরি করে সেগুলোকে 2D স্ক্রিনে প্রজেক্ট (Splat) করা হয়। এরপর আঁকা ছবিটির সাথে তোমার আসল ক্যামেরার ছবির পার্থক্য (**Loss**) মাপা হয় এবং **Gradient Descent** দিয়ে প্রতিটি Gaussian-এর অবস্থান, আকার, ঘূর্ণন ও রঙ ধীরে ধীরে বদলানো হয়—যতক্ষণ না আঁকা ছবি আর আসল ছবি হুবহু মিলে যায়!
4. **Adaptive Density Control (বিভাজন ও ছাঁটাই):**
   অপ্টিমাইজেশনের সময় যেখানে সূক্ষ্ম ডিটেইল কম, সেখানে বড় Gaussian-গুলো ভাগ হয়ে দুটি ছোট Gaussian হয় (**Split/Clone**), আর যেগুলো প্রায় অদৃশ্য ($\alpha \approx 0$), সেগুলো মুছে ফেলা হয় (**Prune**)।

```mermaid
flowchart LR
    IMG["Multi-View 2D Photos / Drone Video"] --> SFM["COLMAP (Camera Poses + Sparse Point Cloud)"]
    SFM --> GS["Initialize 3D Gaussians (Position, Covariance, Opacity, Color)"]
    GS --> RAST["Fast GPU Tile Rasterizer (Alpha Blending 2D Projection)"]
    RAST --> LOSS["Compare with Real Photo (L1 + SSIM Loss)"]
    LOSS -->|"Gradient Descent + Split/Prune"| GS
    RAST --> OUT["Real-Time 100+ FPS 3D Scene (Spatial AI / Digital Twin)"]
```

## ৪. Deep Math, Science & Engineering Layer (গভীর তত্ত্ব — PhD+ মানদণ্ড)

### ক. 3D Gaussian সমীকরণ ও Covariance ভাঙা
কোনো 3D বিন্দু $x$-এ একটি Gaussian-এর ঘনত্ব:
$$G(x) = \exp\left(-\frac{1}{2}(x - \mu)^T \Sigma^{-1} (x - \mu)\right)$$
Gradient Descent-এর সময় $\Sigma$ যেন সবসময় গাণিতিকভাবে বৈধ (Positive Semi-Definite) থাকে, তাই সরাসরি $\Sigma$ না বদলে একে Rotation Matrix ($R$) ও Scale Matrix ($S$)-এ ভেঙে অপ্টিমাইজ করা হয়:
$$\Sigma = R S S^T R^T$$

### খ. Front-to-Back Alpha Blending (রঙ মেশানোর সূত্র)
একটি পিক্সেলের বরাবর সামনে থেকে পেছনে সাজানো $N$ টি Gaussian-এর সম্মিলিত রঙ $C$:
$$C = \sum_{i=1}^{N} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)$$
এখানে $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ হলো **Transmittance** (সামনের মেঘগুলো ভেদ করে পেছনের আলো কতটুকু পৌঁছাতে পারল)। যখনই $T_i$ প্রায় শূন্য হয়ে যায় (অর্থাৎ সামনে ঘন দেয়াল আছে), রেন্ডারার পেছনের Gaussian-গুলো আর হিসাব না করে সাথে সাথে থেমে যায়—এটাই 3DGS-কে এত সুপার-ফাস্ট করে!

### গ. 3D Reconstruction পদ্ধতির তুলনা সারণি

| বৈশিষ্ট্য | Traditional Mesh (Photogrammetry) | NeRF (Neural Radiance Fields) | 3D Gaussian Splatting (3DGS) |
| :--- | :--- | :--- | :--- |
| **উপস্থাপনা (Representation)** | ত্রিভুজ (Triangles + UV Texture) | Implicit Neural Network (MLP) | Explicit 3D Gaussian Ellipsoids |
| **Rendering Speed** | অত্যন্ত দ্রুত (100+ FPS) | খুব ধীর (0.1 – 5 FPS) | অত্যন্ত দ্রুত (**100–200+ FPS**) |
| **কাচ, চুল, গাছের পাতা** | খারাপ (খসখসে বা ভাঙা দেখায়) | চমৎকার | অসাধারণ ফটোরিয়েলিস্টিক |
| **3D Printing / CAD ব্যবহার** | সরাসরি ব্যবহারযোগ্য (`.stl`/`.obj`) | সরাসরি যায় না | সরাসরি যায় না (Mesh এক্সট্রাকশন লাগে) |

### ঘ. Python সিমুলেশন: 1D/Pixel Alpha Blending (3D Gaussian Splatting-এর মূল হৃদপিণ্ড)

```python
import math

def render_pixel_alpha_blending(gaussians_sorted_front_to_back):
    """
    প্রতিটি Gaussian: (name, color_rgb, base_opacity, distance_from_center, sigma)
    Front-to-back Alpha Blending দিয়ে একটি পিক্সেলের চূড়ান্ত রঙ বের করে।
    """
    final_rgb = [0.0, 0.0, 0.0]
    transmittance = 1.0  # শুরুতে ১০০% আলো যেতে পারে

    for name, color, base_alpha, dist, sigma in gaussians_sorted_front_to_back:
        # Gaussian Falloff: কেন্দ্র থেকে দূরে গেলে স্বচ্ছতা কমে
        weight = math.exp(-0.5 * (dist / sigma) ** 2)
        alpha_i = min(0.99, base_alpha * weight)

        for ch in range(3):
            final_rgb[ch] += transmittance * alpha_i * color[ch]

        transmittance *= (1.0 - alpha_i)
        print(f"After {name:14s} | alpha_i={alpha_i:.3f} | Remaining T={transmittance:.3f}")

        if transmittance < 0.01:
            print("  -> Early Ray Termination! (পেছনের Gaussian আর হিসাব করার দরকার নেই)")
            break

    return [round(c, 1) for c in final_rgb]

if __name__ == "__main__":
    # সামনে হালকা নীল কাচ, মাঝে সবুজ পাতা, পেছনে লাল ইটের দেয়াল
    scene = [
        ("Blue Glass",  (50, 150, 255), 0.35, 0.2, 1.0),
        ("Green Leaf",  (30, 200,  60), 0.70, 0.1, 1.0),
        ("Red Brick",   (220, 50,  40), 0.98, 0.0, 1.0),
    ]
    pixel = render_pixel_alpha_blending(scene)
    print(f"\nFinal Blended Pixel RGB: {pixel}")
```

### ঙ. Edge Cases ও Failure Modes (বাস্তব ইঞ্জিনিয়ারিং বিপদ)
1. **Floaters (শূন্যে ভাসমান অবাঞ্ছিত মেঘ):** ছবিতে যদি চলমান মানুষ, গাড়ি বা মোশন ব্লার থাকে, তবে অপ্টিমাইজার শূন্যে অদ্ভুত রঙিন দাগ (**Floaters**) তৈরি করে। সমাধান: স্থির দৃশ্য, উচ্চ শাটার স্পিড এবং ডায়নামিক অবজেক্ট মাস্কিং।
2. **Memory Bloat:** একটি বড় বাড়ির 3DGS ফাইলে ৩০–৫০ লাখ Gaussian থাকতে পারে, যার সাইজ ৫০০ MB থেকে ১ GB ছাড়িয়ে যায়—যা ছোট `ESP` বা মোবাইল ডিভাইসে রাখা কঠিন। সমাধান: **Quantized / Compressed 3DGS** ও Pruning।
3. **Unseen Angles:** তুমি যে দিক থেকে ছবি তোলোনি (যেমন টেবিলের নিচ), সেই দিক থেকে তাকালে 3DGS ছড়িয়ে-ছিটিয়ে থাকা লম্বা রঙের দাগ দেখায়।

## ৫. Game Theory & World Lens (কৌশলগত বিশ্লেষণ ও বাস্তব দুনিয়া)

| Game Theory উপাদান | এই অধ্যায়ের সাথে বাস্তব সংযোগ |
| :--- | :--- |
| **Players & Incentives** | রিয়েল-এস্টেট, সিনেমা/গেম স্টুডিও, রোবোটিক্স কোম্পানি, এবং সাধারণ নির্মাতারা। আগে উচ্চমানের 3D স্ক্যানিং ছিল লাখ টাকার LiDAR ও ব্যয়বহুল স্টুডিওর একচেটিয়া ব্যবসা। |
| **Dominant Strategy** | **Camera-First Spatial AI (3DGS):** যেকোনো সস্তা স্মার্টফোন বা ড্রোন দিয়ে ফটোরিয়েলিস্টিক Digital Twin তৈরি করে রোবট সিমুলেশন, ভার্চুয়াল ট্যুর ও অবকাঠামো পরিদর্শনে ব্যবহার করা। |
| **Red-Ocean / Exploitation Trap** | শুধু চমকপ্রদ 3D ভিজ্যুয়াল বানিয়ে বসে থাকা, কিন্তু আসল সমস্যা (যেমন মাপজোক বা Collision Physics) সমাধান না করা—ইঞ্জিনিয়ারিং কাজে 3DGS-এর সাথে সঠিক স্কেল (Metric Depth) যুক্ত করা জরুরি। |
| **Second-Order Effects** | বাংলাদেশের ঐতিহাসিক স্থাপনা (যেমন ষাট গম্বুজ মসজিদ, লালবাগ কেল্লা) বা প্রাকৃতিক দুর্যোগ-পরবর্তী এলাকার নিখুঁত 3D আর্কাইভ যেকোনো শিক্ষার্থী সাধারণ ড্রোন বা ফোন দিয়েই সংরক্ষণ করতে পারবে! |

## ৬. Ethical & Moral Anchor (ধার্মিকতা, নৈতিকতা ও চরিত্রের ভিত্তি)

* **সৃষ্টিতত্ত্ব ও বিনয়:** আমাদের দুটি চোখ আর মস্তিষ্ক কোনো GPU ক্লাস্টার ছাড়াই প্রতি সেকেন্ডে চারপাশের আলো ও গভীরতা (Parallax) বিশ্লেষণ করে এক নিখুঁত ত্রিমাত্রিক জগত অনুভব করে। Spatial AI আমাদের শেখায়—মানুষের দৃষ্টিশক্তি কত বিস্ময়কর এক নিয়ামত।
* **নৈতিক সীমারেখা (Red Lines):** মানুষের ব্যক্তিগত বাড়িঘর, চেহারা বা সংরক্ষিত স্থাপনার অনুমতি ছাড়া 3D স্ক্যান করে ইন্টারনেটে প্রকাশ করা বা ভুয়া 3D দৃশ্য বানিয়ে প্রতারণা (Deepfake) করা সম্পূর্ণ অনৈতিক।
* **আত্মমূল্যায়ন প্রশ্ন:** আমি কি 3D ও Spatial AI প্রযুক্তিকে ঐতিহ্য সংরক্ষণ, শিক্ষা ও গবেষণার কাজে লাগাচ্ছি, নাকি কারও ব্যক্তিগত গোপনীয়তা লঙ্ঘন করছি?

## ৭. Ultra-Creativity & Cross-Domain Synthesis (জিনিয়াস সংযোগ)

* **Cross-Domain সংযোগ:** **3D Gaussian Splatting**-এর Alpha Blending আর জলরঙের ছবি আঁকা (**Watercolor Glazing**) হুবহু এক—একটার ওপর আরেকটা স্বচ্ছ রঙের স্তর বসিয়ে গভীরতা ও আলো ফুটিয়ে তোলা! আবার **Part-11 (ড্রোন ফটোগ্রামেট্রি)** এবং **Part-10 (রোবট সিমুলেশন)**-এর সাথে 3DGS যুক্ত করলে তুমি তোমার নিজের ঘরের বাস্তব ছবি তুলে তাকেই রোবট ট্রেইনিংয়ের ফটোরিয়েলিস্টিক সিমুলেটর বানিয়ে ফেলতে পারবে (**Real-to-Sim-to-Real**)!
* **"What If?" চ্যালেঞ্জ:** ধরো তুমি একটি ড্রোন দিয়ে একটি ব্রিজের ফাটল বা একটি বাগানের গাছপালা 3D Gaussian Splatting করে স্ক্যান করলে—তুমি কীভাবে ওই 3D দৃশ্যে একটি `ESP`-ভিত্তিক থার্মাল বা আর্দ্রতা সেন্সরের ডেটা ওভারলে করে একটি লাইভ **3D Digital Twin ড্যাশবোর্ড** বানাবে?

## ৮. Build-from-Scratch Challenge (হাতেকলমে প্রমাণ)

1. **Level 0–1 (৳০ ঘরোয়া এক্সপেরিমেন্ট — Parallax ও Alpha Blending পরীক্ষা):**
   - **পরীক্ষা ১ (SfM Parallax):** তোমার তর্জনী আঙুল নাকের সামনে ১৫ সেমি দূরে ধরো। প্রথমে ডান চোখ বন্ধ করে বাম চোখে দেখো, তারপর বাম চোখ বন্ধ করে ডান চোখে দেখো—দেখবে পেছনের দেয়ালের সাপেক্ষে আঙুলটা অনেকখানি সরে যাচ্ছে! এবার হাতটা পুরো লম্বা করে একই পরীক্ষা করো—দেখবে সরণ অনেক কমে গেছে। ক্যামেরা নড়েচড়ে ঠিক এই সরণ (Parallax) মেপেই বস্তুর 3D দূরত্ব বের করে!
   - **পরীক্ষা ২ (Alpha Blending):** দুটি আলাদা রঙের স্বচ্ছ পলিথিন বা রঙিন সেলোফেন কাগজ (যেমন লাল ও নীল) একটার ওপর আরেকটা রেখে আলোর দিকে ধরো—দেখো কীভাবে প্রথম স্তর কিছু আলো আটকে দিয়ে বাকি আলো পরের স্তরে পাঠায় ($1 - \alpha_1$)।
2. **Level 2–3 (Builder / Engineer):**
   - উপরের Python কোডটি রান করো এবং `Blue Glass`-এর `base_alpha` `0.95` করে দেখো কীভাবে Early Ray Termination ঘটে এবং পেছনের ইটের রঙ আর দেখাই যায় না!
   - ফ্রি মোবাইল অ্যাপ (যেমন Luma AI বা Polycam / Nerfstudio) দিয়ে তোমার টেবিলের একটি বস্তুর চারপাশে ২০টি ছবি তুলে নিজের প্রথম 3D Gaussian Splat তৈরি করে ঘুরিয়ে দেখো।
3. **PhD+ (Research & Invention):**
   - Kerbl et al. (SIGGRAPH 2023)-এর মূল **"3D Gaussian Splatting for Real-Time Radiance Field Rendering"** পেপারটি পড়ে ব্যাখ্যা করো কীভাবে 3D Covariance Matrix ($\Sigma$)-কে Jacobian ($J$) ও Viewing Transform ($W$) ব্যবহার করে 2D স্ক্রিন স্পেসে প্রজেক্ট ($\Sigma' = J W \Sigma W^T J^T$) করা হয়।

## ৯. নিজেকে যাচাই করার প্রশ্ন (Self-Check Questions)

1. **NeRF** এবং **3D Gaussian Splatting (3DGS)**-এর মধ্যে মূল পার্থক্য কী এবং 3DGS কেন ১০০+ FPS গতিতে রেন্ডার করতে পারে?
2. **Structure from Motion (SfM / COLMAP)** কীভাবে কেবল 2D ছবি দেখে ক্যামেরার 3D অবস্থান বের করে?
3. **Alpha Blending**-এ **Early Ray Termination** বলতে কী বোঝায়?
4. 3DGS-এ **Floaters** কী কারণে তৈরি হয় এবং এটি কীভাবে কমানো যায়?

## ১০. Mastery Checklist ও নেভিগেশন

- [ ] `Feynman Test` পাস করেছি (রঙিন সাবানের বুদবুদ ও জলরঙের স্তর দিয়ে 3D Gaussian Splatting বোঝাতে পারি)।
- [ ] `SfM`, `3D Covariance`, `Alpha Blending` এবং `NeRF vs 3DGS` পার্থক্য বুঝেছি।
- [ ] `Game Theory` ও নৈতিক সীমারেখা (গোপনীয়তা ও ঐতিহ্য সংরক্ষণ) বিশ্লেষণ করেছি।
- [ ] ৳০ হোম এক্সপেরিমেন্ট বা Python সিমুলেশন সম্পন্ন করেছি।

| পূর্ববর্তী অধ্যায় | মূল সূচিপত্র | পরবর্তী অধ্যায় |
| :--- | :--- | :--- |
| [Lesson 12: Event Cameras, QAT ও Edge AI Compilers](../12-neuromorphic-vision-event-cameras-and-tiny-world-models/lesson-12-neuromorphic-vision-event-cameras-and-edge-ai-compiler.md) | [Part-00-Master-Index](https://github.com/MahediIslamNadim/Part-00-Master-Index) | `Lesson 14 (আসছে)` |
