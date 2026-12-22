using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using TorchSharp;

namespace Projekt___testowanie_i_optymalizacja.Data
{
    public static class ImagePreprocessor
    {
        // ImageNet RGB
        private static readonly float[] Mean =
        {
            0.485f, 0.456f, 0.406f
        };

        private static readonly float[] Std =
        {
            0.229f, 0.224f, 0.225f
        };

        public static torch.Tensor LoadImage(
            string imagePath,
            int width = 224,
            int height = 224,
            bool normalize = false)
        {
            using Image<Rgb24> image =
                Image.Load<Rgb24>(imagePath);

            // Zmiana rozmiaru zdjecia
            image.Mutate(x => x.Resize(width, height));

            int pixelCount = width * height;

            // Uklad CHW
            float[] data = new float[3 * pixelCount];

            image.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < height; y++)
                {
                    Span<Rgb24> row =
                        accessor.GetRowSpan(y);

                    for (int x = 0; x < width; x++)
                    {
                        Rgb24 pixel = row[x];

                        int index = y * width + x;

                        float r = pixel.R / 255f;
                        float g = pixel.G / 255f;
                        float b = pixel.B / 255f;

                        if (normalize)
                        {
                            r = (r - Mean[0]) / Std[0];
                            g = (g - Mean[1]) / Std[1];
                            b = (b - Mean[2]) / Std[2];
                        }

                        data[index] = r;
                        data[pixelCount + index] = g;
                        data[2 * pixelCount + index] = b;
                    }
                }
            });

            return torch.tensor(data).reshape(3, height, width);
        }
    }
}
