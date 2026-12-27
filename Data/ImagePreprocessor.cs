using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using TorchSharp;
using Projekt___testowanie_i_optymalizacja.Training;

namespace Projekt___testowanie_i_optymalizacja.Data
{
    public static class ImagePreprocessor
    {
        // ImageNet RGB.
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
            bool normalize = false,
            bool augmentation = false,
            SerializableRandom? random = null)
        {
            if (string.IsNullOrWhiteSpace(imagePath))
                throw new ArgumentException(
                    "Nie podano ścieżki do obrazu.");

            if (!File.Exists(imagePath))
                throw new FileNotFoundException(
                    "Nie znaleziono obrazu.", imagePath);

            if (width <= 0 || height <= 0)
                throw new ArgumentException(
                    "Rozmiar obrazu musi być większy od zera.");

            if (augmentation && random == null)
                throw new ArgumentNullException(
                    nameof(random));

            int pixelCount = checked(width * height);
            int dataLength = checked(3 * pixelCount);

            using Image<Rgb24> image =
                Image.Load<Rgb24>(imagePath);

            if (augmentation)
            {
                ApplyAugmentation(image, random!);
            }

            image.Mutate(x => x.Resize(width, height));

            // Format CHW
            float[] data = new float[dataLength];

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

                        float r = pixel.R / 255.0f;
                        float g = pixel.G / 255.0f;
                        float b = pixel.B / 255.0f;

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

            return torch.tensor(
                data,
                dtype: torch.float32
            ).reshape(3, height, width);
        }

        private static void ApplyAugmentation(
            Image<Rgb24> image,
            SerializableRandom random)
        {
            // Odbicie poziome
            bool flip = random.NextDouble() < 0.5;

            // Obrót
            float rotation =
                (float)(random.NextDouble() * 20.0 - 10.0);

            // Jasność
            float brightness =
                (float)(0.85 + random.NextDouble() * 0.30);

            // Kontrast 
            float contrast =
                (float)(0.85 + random.NextDouble() * 0.30);

            // Nasycenie 
            float saturation =
                (float)(0.85 + random.NextDouble() * 0.30);

            image.Mutate(x =>
            {
                if (flip)
                    x.Flip(FlipMode.Horizontal);

                x.Rotate(rotation);

                x.Brightness(brightness);

                x.Contrast(contrast);

                x.Saturate(saturation);
            });
        }
    }
}

