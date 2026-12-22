using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;

namespace Projekt___testowanie_i_optymalizacja.Data
{
    public class FoodBatchLoader
    {
        private readonly FoodDataset dataset;

        public FoodBatchLoader(FoodDataset dataset)
        {
            this.dataset = dataset;
        }

        // Obliczanie liczby partii
        public int GetBatchCount(string split, int batchSize)
        {
            if (batchSize <= 0)
                throw new ArgumentException(
                    "Batch size musi być większy od zera.");

            int sampleCount = dataset.LoadSamples(split).Count;

            return (int)Math.Ceiling(
                (double)sampleCount / batchSize);
        }

        // Wczytywanie partii danych

        public (torch.Tensor Images, torch.Tensor Labels) LoadBatch(
            List<FoodSample> samples,
            int startIndex,
            int batchSize,
            int imageSize = 224,
            bool normalize = false,
            bool augmentation = false)
        {
            if (batchSize <= 0)
                throw new ArgumentException(
                    "Batch size musi być większy od zera.");

            if (imageSize <= 0)
                throw new ArgumentException(
                    "ImageSize musi być większy od zera.");

            if (startIndex < 0 || startIndex >= samples.Count)
                throw new ArgumentOutOfRangeException(
                    nameof(startIndex));

            int count = Math.Min(
                batchSize,
                samples.Count - startIndex);

            List<torch.Tensor> imageTensors = new();

            long[] labels = new long[count];

            try
            {
                for (int i = 0; i < count; i++)
                {
                    FoodSample sample = samples[startIndex + i];

                    var image = ImagePreprocessor.LoadImage(
                        sample.ImagePath,
                        imageSize,
                        imageSize,
                        normalize,
                        augmentation);

                    imageTensors.Add(image);

                    labels[i] = sample.Label;
                }

                var images = torch.stack(
                    imageTensors.ToArray(), 0);

                var labelTensor = torch.tensor(labels);

                return (images, labelTensor);
            }
            finally
            {
                foreach (var tensor in imageTensors)
                {
                    tensor.Dispose();
                }
            }
        }
    }
}


