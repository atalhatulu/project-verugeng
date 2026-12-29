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

## Durum

Faz 1b (prosedürel erozyonlu `Geometry Clipmap` arazi, çok ölçekli PBR + sky IBL, yürüme/uçuş kontrolleri, `F3` FPS/telemetri HUD'u ve `F5` güvenli gölgelendirici sıcak yükleme) AMD Radeon RX 5500 XT üzerinde 0 doğrulama hatası / 0 uyarı ile tamamlandı. Faz 2a (CSM gölge haritası, GTAO, froxel hacimsel sis, otomatik pozlama, bloom, TAA) sırada.
