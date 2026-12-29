# Project Verugeng (`Ve(ra)Ru(st)G(ame)Eng(ine)`)

## Amaç

Rust ve Vulkan (`ash`) ile geliştirilecek, ilk aşamada tamamen prosedürel üretimi temel alan gerçekçi doğa, ışık ve fizik simülasyon motorudur. Hobi ve AR-GE odaklıdır; acele etmeden, adım adım büyüyen bir yapı hedeflenir. İlham noktası: BlackSpace Engine (Crimson Desert) tarzı canlı çevre, su, atmosfer, ışık ve kırılabilir doğa etkileşimi.

## Temel İlkeler

- **Önce prosedürel yaklaşım:** Hazır 3B model ve doku darboğazına takılmadan matematik ve GPU hesaplamasıyla üretim.
- **Dikey dilimler:** Acele etmeden, her sistemi tek tek çalışan parçalar halinde büyütmek.
- **Akıllı gerçekçilik:** Kaba poligon yükü yerine akıllı gölgelendirici ve fiziksel simülasyon teknikleri.

## Basit Yol Haritası (Taslak)

1. **Faz 0 — Mimari ve Araştırma:** Alt ajanlarla (subagent) mimari kararlar, paket (crate) yapısı ve Vulkan hesaplama/görüntüleme boru hattının netleştirilmesi.
2. **Faz 1 — Temel Çekirdek:** Pencere, serbest kamera, temel Vulkan görüntüleyici ve ilk prosedürel arazi + gökyüzü/güneş ışığı.
3. **Faz 2 — Yüzey ve Atmosfer Gerçekçiliği:** Erozyon, prosedürel PBR yüzeyler, gerçekçi ışıklandırma ve hacimsel bulut/sis.
4. **Faz 3 — Su ve Doğa Fiziği:** Etkileşimli su fiziği (dalga + sığ su), rüzgar alanı ve prosedürel kırılabilir ağaç/dal sistemleri.

## Durum

Başlangıç aşaması — klasör ve temel kapsam oluşturuldu, mimari araştırma sırada.
