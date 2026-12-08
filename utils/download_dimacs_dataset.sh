base_url="https://mat.tepper.cmu.edu/COLOR/instances"

files=(
  fpsol2.i.1.col fpsol2.i.2.col fpsol2.i.3.col
  inithx.i.1.col inithx.i.2.col inithx.i.3.col
  mulsol.i.1.col mulsol.i.2.col mulsol.i.3.col mulsol.i.4.col mulsol.i.5.col
  zeroin.i.1.col zeroin.i.2.col zeroin.i.3.col
  queen5_5.col queen6_6.col queen7_7.col queen8_8.col
  queen9_9.col queen10_10.col queen11_11.col queen12_12.col
  queen13_13.col queen14_14.col queen15_15.col queen16_16.col
  latin_square_10.col
)

for f in "${files[@]}"; do
  curl -fL -O "${base_url}/${f}"
done

mv *.col ../tests/dimacs_dataset_raw/