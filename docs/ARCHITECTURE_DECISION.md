# Project Verugeng — Mimari Karar Belgesi (Faz 0)

- **Tarih:** 2026-12-29 11:54
- **Kaynak:** 10 Ajanlı Mimari Mahkeme (3 Plancı, 3 Savunmacı, 3 Saldırıcı, 1 Hakim)
- **Donanım Profili:** AMD Radeon RX 5500 XT (RADV NAVI14 / RDNA1), Vulkan 1.4.363 (Mesa 26.3.3), Arch Linux
- **Araç Zinciri:** `rustc 1.100.1`, `cargo 1.100.1`, `glslc` (`slangc` kurulu değil; `VK_LAYER_KHRONOS_validation` Faz 0 ön koşulu olarak kurulacak)

---

## 1. Karşılaştırmalı Değerlendirme Tablosu

| Kriter | Plan 1 | Plan 2 | Plan 3 |
| --- | --- | --- | --- |
| İlk Çalışan Çıktı Hızı | 9/10 | 4/10 | 6/10 |
| RDNA1 / Vulkan 1.3+ Uyumu | 8/10 | 8/10 | 6/10 |
| Faz 2-3 Ölçeklenebilirliği | 5/10 | 9/10 | 5/10 |
| Karmaşıklık ve Sürdürülebilirlik | 8/10 | 4/10 | 6/10 |
| **Toplam (40 üzerinden)** | **30/40** | **25/40** | **23/40** |

## 2. Savunma ve Saldırıların Değerlendirilmesi

**Plan 1 (Pragmatik Dikey Dilim Mimari)**
- **Haklı bulunan eleştiriler:** Saldırıcı 1'in "10-12 geçiş" eşiği eleştirisi yerindedir. Erozyon, normal ve aşınma haritaları, basamaklı gölge haritası (CSM), yarı/çeyrek çözünürlüklü hacimsel bulut (`raymarching`, zamansal biriktirme, üst örnekleme), sis, sığ su ve dal çizimi birlikte ele alındığında geçiş sayısı Faz 2-3'te 15-20'yi rahatlıkla aşar; elle yazılmış `sync.rs` bariyerleri düğümlenir ve geçici bellek örtüştürmesi (`aliasing`) olmadan olası 4 GB VRAM sınırı zorlanır. Ayrıca `vkDeviceWaitIdle` tabanlı yenileme dinamik kaynak ömrünü taşımaz; `wind_flora.rs` için sabit zaman adımı ve geri okuma sınırı tanımlanmamıştır. 2.5B yükseklik haritası ile yerel 3B örgü yamalarının birleşimi de "sonra eklenir" notuyla çözülemez.
- **Çürütülen veya abartılan iddialar:** Saldırıcı 1'in Faz 1'de `compute` eleme (`frustum`/`Hi-Z`), `vkCmdDrawIndexedIndirectCount` ve `async compute` eksikliği üzerinden yaptığı ağır eleştiri erkendir. Sabit halkalı `Geometry Clipmap` zaten düzenli ve önbellek dostudur; ölçüm yapılmadan `async compute` zamanlayıcısı kurmak tek geliştiricide gereksiz eşzamanlama yükü üretir. Buna karşılık Savunmacı 1'in "yeniden yazım gerekmez" vurgusu iyimserdir; Faz 2 başında sınırlı bir mimari evrim zorunludur.

**Plan 2 (GPU-Öncelikli Modern Veri Odaklı Mimar)**
- **Haklı bulunan eleştiriler:** Saldırıcı 2'nin aşırı mühendislik ve ilk üçgen gecikmesi tespiti güçlüdür. Depoda yalnızca `README.md` varken beş `crate`, tam RHI katmanı, 9 Vulkan cihaz özelliği, `notify` dosya izleyicisi, seyrek SDF tuğlaları (`sdf_brick.rs`) ve FFT su çözücüsü hobi/AR-GE ivmesini erken kırar. Daha kritik risk `glslc` ortamında `buffer_device_address` (BDA / `GL_EXT_buffer_reference`) ile Rust `#[repr(C)]` yapıları arasındaki yerleşim uyuşmazlıklarının derleme anında yakalanamamasıdır. Doğrulama katmanı kurulsa bile ham 64-bit işaretçi taşmaları RADV üzerinde sessiz bellek bozulmasına ve kaynağı belirsiz `VK_ERROR_DEVICE_LOST` çökmelerine yol açar.
- **Çürütülen veya abartılan iddialar:** Saldırıcı 2'nin tüm modern araçları aynı sepete koyup reddetmesi fazladır. `timelineSemaphore` ve ertelenmiş silme kuyruğu, doğrusal geçiş tablosu ve yalnızca doku dizisine dönük sınırlı `bindless` (`UPDATE_AFTER_BIND`, `PARTIALLY_BOUND`) BDA kadar kırılgan değildir; doğrulama katmanıyla uyumludur ve Faz 2 maliyetini düşürür.

**Plan 3 (Simülasyon-Çekirdek Ayırımı Mimarisi)**
- **Haklı bulunan eleştiriler:** Saldırıcı 3'ün "çift gerçeklik" eleştirisi belirleyicidir. Erozyon, sığ su ve rüzgar `compute` tarafına taşındığında gerçek durum VRAM üzerinde yaşar; buna rağmen dal kırılmasını CPU'daki `fracture.rs` içinde tutmak ya gecikmeli geri okuma ya da aynı fiziğin Rust ve GLSL'de iki kez yazılmasını dayatır. Her sabit adımda tümü değişen `WaterGrid` ve `WindGrid` üzerinde `DirtyRegion` anlamını yitirir; `frames-in-flight = 2` altında `WorldState` -> `RenderSnapshot` -> geçici arabellek aktarımı gereksiz PCIe ve bellek vergisi yaratır. `glam` üzerine ayrı `verugeng-math` `crate`'i açmak da gereksiz sürtünmedir.
- **Çürütülen veya abartılan iddialar:** Plan 3'ün bütünüyle yararsız olduğu iddiası haksızdır. Sabit zaman adımlı döngü (`FixedStepClock`), ölüm sarmalı koruması, tohumlu belirlenimci üreteç ve CPU referans doğrulama testleri sayısal kararlılık için doğrudan değerlidir.

## 3. Nihai Hüküm

**Ana omurga:** **Plan 1 (Pragmatik Dikey Dilim Mimarisi)** bağlayıcı temel seçilmiştir. Tek ikili `crate`, Faz 1a/1b bölünmesi, Vulkan 1.3 çekirdeği ve RDNA1'in güçlü `raster` + `compute` karakteriyle doğrudan örtüşen `Geometry Clipmap` yapısı ilk çalışan doğa sahnesine en kısa ve güvenli yolu sunar.

**Diğer planlardan benimsenen somut parçalar:**
- **Plan 2'den:** `timelineSemaphore` ve semafor değerine bağlı ertelenmiş silme kuyruğu; kaynak kullanım maskeli yalın doğrusal geçiş tablosu (Faz 1b sonu / Faz 2 başı); Faz 2'de geçici bellek örtüştürmesi (`aliasing`), `vkCmdDrawIndexedIndirectCount` ile GPU elemesi ve doku tarafına sınırlı `bindless`; VRAM kesinleşene kadar 4 GB muhafazakâr bütçe.
- **Plan 3'ten:** `FixedStepClock` (`dt = 1/60 s`, `0.25 s` üst sınır, kare başına adım tavanı, `alpha` ara değerleme); eksen/birim sözleşmesi ve tohumlu belirlenimci üreteç (`SplitMix64`/PCG); yalnızca başlıksız birim testlerinde çalışan CPU referans modülü (`sim_ref`).

**Kesin olarak reddedilenler:**
- Faz 0-1'de beş `crate` bölünmesi (`verugeng-math` veya erken `vg-rhi`/`vg-graph` ayrımı).
- Başlangıçtan itibaren BDA (`GL_EXT_buffer_reference`) ve `scalarBlockLayout` bağımlılığı.
- Canlı kare döngüsünde `WorldState` -> `RenderSnapshot` kopyasıyla tüm ızgara verilerini CPU üzerinden pompalamak.
- Faz 0-1'de seyrek SDF tuğlaları, FFT su, `notify` dosya izleyicisi, tam otomatik `render graph` derleyicisi ve `async compute` zamanlayıcısı.
- `VK_LAYER_KHRONOS_validation` kurulmadan herhangi bir Vulkan çizim veya `compute` kodu yazılması.

## 4. Bağlayıcı Mimari Kararlar (ADR Özeti)

- **Workspace / crate yapısı:** Faz 0 ve Faz 1 boyunca **tek ikili `crate`** (`src/core`, `src/gfx`, `src/world`, `src/sim_ref`, `src/app`). `src/world` ve `src/sim_ref` modüllerinin ham `ash` tiplerini içe aktarması yasaktır. Çoklu `crate` bölünmesi yalnızca somut derleme süresi veya yeniden kullanım kanıtı oluştuğunda yapılabilir.
- **Vulkan profili ve zorunlu ön koşullar (`VK_LAYER_KHRONOS_validation` dahil):** Hedef **Vulkan 1.3** çekirdeğidir (`dynamicRendering`, `synchronization2`, `timelineSemaphore`); eski `VkRenderPass` ve `VkFramebuffer` kullanılmaz. Arch üzerinde `vulkan-validation-layers` ve `vulkan-tools` kurulmadan çizim kodu yazılamaz. Hata ayıklama derlemelerinde doğrulama katmanı ve `VK_EXT_debug_utils` zorunludur. `vulkaninfo` ile RX 5500 XT VRAM kapasitesi (4 GB/8 GB) ve özellik desteği belgelenir; doğrulanana dek 4 GB tavanı uygulanır.
- **Bellek ayırıcı:** **`gpu-allocator`** kullanılır ve sürümü `Cargo.lock` içinde kilitlenir. Faz 2'de ara render hedefleri için havuz/geçici bellek örtüştürmesi (`aliasing`) eklenir.
- **Pencere ve girdi katmanı:** **`winit`** seçilmiştir (yeniden boyutlandırma, 0x0 küçültme güvenliği, ham klavye/fare). Matematik için ek sarmalayıcı olmadan doğrudan **`glam`** kullanılır (sağ-el, Y-yukarı, metre, ters-Z `D32_SFLOAT`, `GREATER_OR_EQUAL`).
- **Gölgelendirici dili ve sıcak yükleme:** `slangc` olmadığından **GLSL 460** ve `glslc --target-env=vulkan1.3` (`#include` ve `-MD` takibi ile) kullanılır. Faz 1a'da yalnızca `build.rs` derlemesi (`OUT_DIR`, hatada derlemeyi durdurma) bulunur. Faz 1b'de dosya izleyicisi olmadan **F5 ile elle tetiklenen** yenileme eklenir: derleme hatasında eski `pipeline` korunur, başarıda `timelineSemaphore` ertelenmiş silme kuyruğuyla `vkDeviceWaitIdle` çağırmadan takas yapılır.
- **Arazi temsili (Faz 1 ve Faz 2-3 geçiş yolu):** Faz 1'de `compute` `heightmap` üzerinde sabit halkalı **`Geometry Clipmap`** kullanılır. Aynı 2B doku düzeni Faz 2 erozyon ve Faz 3 sığ su (`SWE`) çözücüsüyle doğrudan paylaşılır. Faz 2'de uzak örgü ve bitki için `vkCmdDrawIndexedIndirectCount` eklenir. Mağara/kemer (2.5B ötesi) Faz 0-2 dışındadır; gerekirse Faz 3 sonrasında birleşim çatlağı ve gölge sürekliliği çözümlenmiş ayrı bir ADR ile ele alınır.
- **Zamanlama ve fizik/simülasyon ayrımı:** Döngü `FixedStepClock` ile sabit `dt = 1/60 s` (gerekirse `1/120 s` fizik alt adımı, `0.25 s` üst sınır) çalışır. Canlı ortamda (Faz 2-3) erozyon, su, rüzgar ve dal gerilimi için **GPU tek gerçeklik kaynağıdır**; ana döngüde senkron geri okuma yasaktır. `src/sim_ref` yalnızca başlıksız birim testlerinde (kütle korunumu, `NaN` sınırı, tohum tekrarlanabilirliği) kullanılır; GPU sapması gerektiğinde en az 2 kare gecikmeli eşzamansız tamponla `epsilon` toleransına göre denetlenir.

## 5. Küçükten Büyüğe Nihai Uygulama Planı

- **Faz 0 — Ön Koşullar ve Temel Sözleşme**
  - *Hedef:* Doğrulama ortamını, donanım sınırlarını ve temel iskeleti kilitlemek.
  - *Dokunulacak Modüller:* `Cargo.toml`, `Cargo.lock`, `src/core/{clock.rs, rng.rs, config.rs}`, `src/sim_ref/mod.rs`.
  - *Bitti Kriteri:* `VK_LAYER_KHRONOS_validation` aktif; `vulkaninfo` çıktısı (VRAM ve Vulkan 1.3 özellikleri) belgeli; `cargo test` içinde `FixedStepClock` ve tohumlu RNG testleri geçer; `rustc/cargo 1.100.1` ile iskelet temiz derlenir.

- **Faz 1a — Hatasız Vulkan Çekirdeği ve Serbest Kamera**
  - *Hedef:* İlk boş sahneyi ters-Z ve sıfır doğrulama hatasıyla çalıştırmak.
  - *Dokunulacak Modüller:* `build.rs`, `src/main.rs`, `src/app.rs`, `src/camera.rs`, `src/gfx/{context.rs, swapchain.rs, resources.rs, pipeline.rs, shader.rs, sync.rs}`.
  - *Bitti Kriteri:* Yeniden boyutlandırma, 0x0 küçültme ve 10 dakikalık kamera gezintisinde doğrulama **0 hata, 0 uyarı**; GPU zaman damgası çalışır; test ızgarası ters-Z ile doğru kırpılır.

- **Faz 1b — İlk İşlemsel Arazi, Gökyüzü ve Güvenli Sıcak Yükleme**
  - *Hedef:* Ekranda ilk doğa görüntüsünü ve hızlı gölgelendirici döngüsünü almak.
  - *Dokunulacak Modüller:* `shaders/{common/, terrain/heightmap.comp, terrain/clipmap.vert, terrain/clipmap.frag, sky/sky.frag}`, `src/world/{terrain.rs, sky.rs}`, `src/gfx/{pass_table.rs, shader.rs, sync.rs}`.
  - *Bitti Kriteri:* En az 4 `clipmap` halkası T-junction çatlağı olmadan çizilir; güneş yönü gökyüzü ve araziyi anında günceller; F5 hatalı gölgelendiricide çökmez, geçerlisini `timelineSemaphore` ertelenmiş silmeyle 1 saniye altında değiştirir; 1080p kare süresi ≤ 16,6 ms.

- **Faz 2 — Erozyon, Prosedürel PBR ve Hacimsel Atmosfer**
  - *Hedef:* Doğrusal geçiş tablosu ve VRAM bütçesiyle gerçekçi yüzey ve ışıklandırmaya geçmek.
  - *Dokunulacak Modüller:* `shaders/{erosion/, clouds/, terrain/}`, `src/world/{erosion.rs, atmosphere.rs, terrain.rs}`, `src/gfx/{pass_table.rs, resources.rs, bindless_tex.rs}`, `src/sim_ref/erosion_ref.rs`.
  - *Bitti Kriteri:* `sim_ref` küçük ızgara kütle korunumu ve determinizm testlerini geçer; GPU erozyon aynı tohumla tekrarlanabilir; `sampler2DArray` (veya sınırlı doku `bindless`) PBR katmanları, CSM, `vkCmdDrawIndexedIndirectCount` elemesi, froxel sis ve zamansal düşük çözünürlüklü bulut geçici bellek örtüştürmesiyle 1080p kare süresi ve VRAM bütçesi içinde (en az kararlı 30 FPS) doğrulama **0 hata** ile çalışır.

- **Faz 3 — Etkileşimli Su, Rüzgar ve Kırılabilir Dal Sistemleri**
  - *Hedef:* GPU tek gerçeklikli dinamik doğa ve kırılma etkileşimini kararlı biçimde çalıştırmak.
  - *Dokunulacak Modüller:* `shaders/{water/, wind_flora/}`, `src/world/{water.rs, wind_flora.rs}`, `src/gfx/pass_table.rs`, `src/sim_ref/water_ref.rs`.
  - *Bitti Kriteri:* `compute` sığ su (`SWE`) veya dalga çözücüsü `NaN` üretmeden kıyı tepkisi verir; ortak GPU rüzgar alanı suyu ve dalları birlikte sürer; dal kırılması ana döngüde senkron geri okuma olmadan eşik üstünde ayrı gövde olarak tetiklenir; 10 dakikalık testte `gpu-allocator` bellek kullanımı sabittir ve doğrulama temizdir.
