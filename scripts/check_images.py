from PIL import Image
import os
PLOTS_DIR = r'C:\Users\91953\Desktop\IIP ML projects\House-Price-Prediction\outputs\plots'
for fname in os.listdir(PLOTS_DIR):
    if fname.lower().endswith('.png'):
        p = os.path.join(PLOTS_DIR, fname)
        print(fname, 'exists', os.path.getsize(p))
        try:
            img = Image.open(p)
            print('  format', img.format, 'size', img.size, 'mode', img.mode)
        except Exception as e:
            print('  OPEN ERROR', e)
