# Project Verugeng — Klasör ve Katman Yapısı

Bu belge projenin tek yönlü katman sınırlarını ve hangi kodun nereye yazılacağını tanımlar.
Kurallar `tests/architecture_boundaries.rs` tarafından her `cargo test` koşusunda otomatik denetlenir.

## Bağımlılık Yönü (Çevrimsiz DAG)

```text
src/main.rs
  └── src/app/      (orkestrasyon: core + scene + gfx kullanabilir)
        ├── src/gfx/   (GPU veri sözleşmeleri, VRAM bütçesi, hedef planı; app YASAK)
        ├── src/scene/ (kamera, atmosfer/güneş, arazi ayarı; gfx/app/ash/winit/gpu_allocator YASAK)
        └── src/core/  (sıfır iç bağımlılık: koordinatlar, saat, RNG, yapılandırma, hata)
```

## Katman Sorumlulukları

| Katman | Dizin | Sorumluluk | Yasaklı Bağımlılık |
| --- | --- | --- | --- |
| Çekirdek | `src/core/` | Koordinat sözleşmesi, `FixedStepClock`, `SeededRng`, `EngineConfig`, `EngineError` | `scene`, `gfx`, `app`, `ash`, `winit`, `gpu_allocator` |
| Sahne | `src/scene/` | `FreeCamera`, `SunState`, `AtmosphereParams`, `TerrainConfig`, `SceneState` | `gfx`, `app`, `ash`, `winit`, `gpu_allocator` |
| Grafik | `src/gfx/` | `FrameUniforms`, `AtmosphereUniforms`, `VramBudgetTracker`, `RenderTargetPlan`, `ShaderEntry` ve `vulkan/` (tüm `ash`/`gpu-allocator` arka ucu burada izole) | `app` |
| Uygulama | `src/app/` | `input.rs` (serbest kamera + güneş kontrolü), `window_app.rs` (`winit 0.30` döngüsü), açılış doğrulaması | Yok |
| Gölgelendirici | `shaders/` | `common/` ortak GLSL 460 başlıkları ve derlenecek `.vert`/`.frag`/`.comp` dosyaları (`build.rs` ile `OUT_DIR` altına derlenir) | — |
| Sınır Testi | `tests/` | Otomatik katman sınırı ve mimari denetimleri | — |

## Hangi Kod Nereye Yazılır?

- Matematik/saat/RNG/config gibi motordan bağımsız yardımcılar → `src/core/`
- Kamera, güneş, bulut/atmosfer parametreleri, arazi yapılandırması → `src/scene/`
- Vulkan cihazı, swapchain, pipeline, VRAM takibi, uniform yerleşimleri → `src/gfx/`
- `winit` olay döngüsü ve katman orkestrasyonu → `src/app/`
