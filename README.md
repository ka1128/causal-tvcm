# 全国一斉TVCMの効果測定（Causal Impact / エリアテスト）

note記事「（記事タイトル）」の分析コードです。
数字はすべて架空のデータです。

## 構成
- generate_data.py：全国の週次データを作る
- generate_geo_data.py：10地区の週次データを作る（エリアテスト用）
- notebooks/：分析のノートブック（02 春フェア → 03 3キャンペーン比較 → 04 TV単体の分離 → 05 エリアテスト）
- figures/：記事の図

## 環境
Python 3.12、CausalPy
