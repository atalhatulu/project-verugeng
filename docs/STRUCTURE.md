# Project Verugeng — Klasör ve Katman Yapısı

Bu belge projenin tek yönlü katman sınırlarını, hangi kodun nereye yazılacağını ve güncel modül envanterini tanımlar.
Kurallar `tests/architecture_boundaries.rs` tarafından her `cargo test` koşusunda otomatik denetlenir (yorumlar ve
string literal'ler taramadan çıkarılır; `use crate::gfx as g;` gibi takma adlı import'lar da yakalanır).

## Bağımlılık Yönü (Çevrimsiz DAG)

```text
src/main.rs
  └── src/app/      (orkestrasyon: core + scene + gfx kullanabilir)
        ├── src/gfx/   (GPU veri sözleşmeleri, VRAM bütçesi, hedef planı; app YASAK)
        ├── src/scene/ (kamera, atmosfer/güneş, arazi ayarı, sahne runtime; gfx/app/ash/winit/gpu_allocator YASAK)
        └── src/core/  (sıfır iç bağımlılık: koordinatlar, saat, RNG, yapılandırma, hata)

src/sim_ref/ (CPU referans simülasyonları: gfx/app/ash/winit/gpu_allocator YASAK)
```

## Katman Sorumlulukları

| Katman | Dizin | Sorumluluk | Yasaklı Bağımlılık |
| --- | --- | --- | --- |
| Çekirdek | `src/core/` | Koordinat sözleşmesi, `FixedStepClock`, `SeededRng`, `EngineConfig`, `EngineError` | `scene`, `gfx`, `app`, `ash`, `winit`, `gpu_allocator` |
| Sahne | `src/scene/` | `FreeCamera`, `SunState`, `AtmosphereParams`, `TerrainConfig`, `SceneState`, `runtime.rs` (RON sahne çözümleme), `presets.rs` (lab presetleri), `cloth.rs`, `buoyancy.rs`, `world.rs` | `gfx`, `app`, `ash`, `winit`, `gpu_allocator` |
| Grafik | `src/gfx/` | `gpu_types.rs` (`FrameUniforms` vb.), `budget.rs` (`VramBudgetTracker`), `png_writer.rs`, `gltf_loader.rs` ve `vulkan/` (tüm `ash`/`gpu-allocator` arka ucu burada izole) | `app` |
| Uygulama | `src/app/` | `input.rs` (serbest kamera + güneş kontrolü), `window_app.rs` (`winit 0.30` döngüsü + `--screenshot` / `--smoke-frames`), `editor/` (egui tabanlı editör: `mod.rs`, `inspector.rs`, `viewport.rs`, `workbench.rs`, paneller) | Yok |
| Gölgelendirici | `shaders/` | `common/` ortak GLSL 460 başlıkları (`frame_constants.glsl` = `FrameUniforms` std140 aynası) ve derlenecek `.vert`/`.frag`/`.comp` dosyaları (`build.rs` `glslc` ile `OUT_DIR` altına derler) | — |
| Sınır Testi | `tests/` | `architecture_boundaries.rs`: katman sınırı denetimi | — |

## Güncel Modül Envanteri (2027-01)

| Dizin | Dosya | Satır |
| --- | ---: | ---: |
| `src/core` | 6 | 376 |
| `src/scene` | 13 | 9 567 |
| `src/sim_ref` | 3 | 175 |
| `src/gfx` | 28 | 22 427 |
| `src/gfx/vulkan` | 21 | 21 295 |
| `src/app` | 14 | 10 211 |
| `src/app/editor` | 10 | 7 338 |
| `shaders` | 63 | 8 815 |
| `tests` | 1 | 201 |

En büyük dosyalar: `src/gfx/vulkan/foliage.rs`, `src/gfx/vulkan/terrain.rs`, `src/gfx/vulkan/mod.rs`,
`src/gfx/vulkan/post.rs`, `src/app/window_app.rs`, `src/scene/world.rs`, `shaders/terrain/clipmap.frag`.

## Hangi Kod Nereye Yazılır?

- Matematik/saat/RNG/config gibi motordan bağımsız yardımcılar → `src/core/`
- Kamera, güneş, bulut/atmosfer parametreleri, arazi yapılandırması, sahne RON çözümleme → `src/scene/`
- Vulkan cihazı, swapchain, pipeline, VRAM takibi, uniform yerleşimleri → `src/gfx/`
- `winit` olay döngüsü, katman orkestrasyonu, editör arayüzü → `src/app/`
- CPU'da doğrulanan referans simülasyonlar (FFT/SWE/erozyon karşılaştırması) → `src/sim_ref/`

## Doğrulama Alışkanlıkları

- `cargo test` → 149 test (142 lib + 2 main + 5 arch).
- `cargo clippy --all-targets` → 0 uyarı zorunlu.
- **Validation** yalnızca debug build'de açıktır: `cargo build` + `--scene=<ad> --smoke-frames 8 --no-hud`
  çıktısındaki `validation N error(s), M warning(s)` satırı 0/0 olmalı. Release build'de bu sayı raporlanmaz.
  `gamescope` altında koşarken tek bir `VK_EXT_swapchain_maintenance1` hatası görünür; bu gamescope WSI
  katmanının kendi uzantısını eksik bağımlılıkla eklemesinden gelir, motorun hatası değildir.
- Görsel doğrulama: `--screenshot <yol>` (PNG sıkıştırmalı, ~2.5 MB/1080p kare) + `--cam=x,y,z,pitch,yaw`.
  Masaüstünü meşgul etmemek için: `gamescope --backend headless -W 1920 -H 1080 -r 60 -- ./target/debug/verugeng ...`
- Lab presetleri (`water_lab`, `cloth_lab`, `fog_lab`, `sea_5x5`, `waterfall_lab`) **şablon sahiplidir**:
  `setup_preset` sim durumunu (floating body, kumaş, bulut) yeniden kurar; `.scene.ron` bunları taşımaz.
