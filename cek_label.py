from pathlib import Path
import statistics

files = list(Path("AcneDataset/train/labels").glob("*.txt"))
areas = [float(p[3]) * float(p[4])
         for f in files
         for p in (l.split() for l in f.read_text().splitlines())
         if len(p) >= 5]
print("gambar:", len(files), "| kotak:", len(areas))
print("kotak per gambar:", round(len(areas) / len(files), 2))
print("median luas kotak:", round(statistics.median(areas), 3), "(1.0 = seluruh gambar)")