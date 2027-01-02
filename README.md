# Project Verugeng (`Ve(ra)Ru(st)G(ame)Eng(ine)`)

## Amaç

Rust ve Vulkan (`ash`) ile geliştirilecek, ilk aşamada tamamen prosedürel üretimi temel alan gerçekçi doğa, ışık ve fizik simülasyon motorudur. Hobi ve AR-GE odaklıdır; acele etmeden, adım adım büyüyen bir yapı hedeflenir. İlham noktası: BlackSpace Engine (Crimson Desert) tarzı canlı çevre, su, atmosfer, ışık ve kırılabilir doğa etkileşimi.

## Temel İlkeler

- **Önce prosedürel yaklaşım:** Hazır 3B model ve doku darboğazına takılmadan matematik ve GPU hesaplamasıyla üretim.
- **Dikey dilimler:** Acele etmeden, her sistemi tek tek çalışan parçalar halinde büyütmek.
- **Akıllı gerçekçilik:** Kaba poligon yükü yerine akıllı gölgelendirici ve fiziksel simülasyon teknikleri.

## Yol Haritası (Görsel Öncelikli)

Mimari kararlar ve donanım bütçesi ayrıntıları için [docs/ARCHITECTURE_DECISION.md](docs/ARCHITECTURE_DECISION.md) belgesine bakın.

1. **Faz 0 — Doğrulama, VRAM Bütçesi ve Temel İskelet:** `vulkan-validation-layers` kurulumu, tek ikili `crate` iskeleti ve `VK_EXT_memory_budget` takibi (RX 5500 XT 4 GB VRAM / `3.02 GiB` kullanılabilir bütçe).
2. **Faz 1a — HDR Vulkan 1.3 Çekirdeği ve Fiziksel Gökyüzü:** `winit` + `ash` + `gpu-allocator`, `R11G11B10_UFLOAT` HDR + ters-Z `D32_SFLOAT`, Hillaire 2020 LUT gökyüzü/atmosfer, AgX/ACES ton eşleme.
3. **Faz 1b — Fotogerçekçi Temel Arazi ve Prosedürel PBR:** `compute` `heightmap` + statik jeolojik şekillendirme, 4+ halkalı `Geometry Clipmap`, triplanar çok ölçekli prosedürel PBR, sky IBL/SH ve F5 sıcak yükleme.
4. **Faz 2a — Işık, Gölge ve Derinlik Gerçekçiliği:** CSM (PCF/PCSS), GTAO, hava perspektifi + froxel hacimsel sis, otomatik pozlama, bloom, TAA ve geçici hedef bellek örtüştürmesi (`aliasing`).
5. **Faz 2b — Hacimsel Bulut, Görsel Su ve Bitki Örtüsü:** Zamansal hacimsel bulutlar (bulut gölgeleri dahil), analitik Gerstner görsel su (Fresnel, soğurma, köpük, SSR), `vkCmdDrawIndexedIndirectCount` ile prosedürel çimen/kaya/ağaç ve vertex rüzgar salınımı.
6. **Faz 3 (Sonra) — Dinamik Fizik Simülasyonları:** Gerçek zamanlı erozyon, `SWE` sığ su, ortak 3B rüzgar alanı, kırılabilir ağaç/dal ve `sim_ref` doğrulama testleri.

## Terrain Shader Varyantları

`--terrain-variant <default|balanced|low|compat>` (veya `VERUGENG_TERRAIN_VARIANT`) başlangıçta seçilir; tablo `shaders/terrain/clipmap.variants`, plan `docs/TERRAIN_VARIANTS_PLAN.md`. `default` = kalite referansı (önceki sürümle piksel-özdeş), `balanced` düşük anizotropi + 2 eksen makro, `low` ağır blokları (POM, makro kaya, PCSS, mevsim, su altı, nokta ışık) kapatır. RX 5500 XT, `terrain` 1920×1080: **default 4.20 ms · balanced 3.97 · low 2.65 · compat 4.20** (toplam 16.07 / 15.81 / 14.52 / 16.06), dördü de `validation 0 error(s), 0 warning(s)`, `spirv-val` temiz.

## Durum

Faz 0 → Faz 1a/1b → Faz 2a → Faz 2b-1/2b-2/2b-3 → Faz 3 tamamlandı (`AMD Radeon RX 5500 XT`). Kare kaydı bildirimsel **render graph** üzerinden yapılır (`src/gfx/vulkan/graph.rs`, bkz. `docs/ARCHITECTURE_DECISION.md` §7). Test: **191 geçen / 0 kırık** (`182` lib + `3` main + `6` arch). Debug build'de `VK_LAYER_KHRONOS_validation` açıkken `--scene=terrain`, `--tree-lab`, `--scene=cloth_lab` → `validation: 0 error(s), 0 warning(s)` (gamescope altında yalnız `VK_EXT_swapchain_maintenance1` WSI uyarısı). 1920×1046 karede VRAM ~**599 MiB**. Release, `terrain` 1920×1080 (default varyant): 16.1 ms (sky 0.22 · shadow 0.38 · terrain 4.20 · aof 2.21 · clouds 1.70 · water 2.52 · foliage 4.12 [setup 1.91 + draw 2.21] · post 0.75). Sabit kamera referans görüntüleri `screenshots/` klasöründedir (Git dışı).
