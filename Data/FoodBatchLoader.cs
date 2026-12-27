using Projekt___testowanie_i_optymalizacja.Training;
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
        private int ClassCount => dataset.GetClassCount();

        private readonly FoodDataset dataset;

        public FoodBatchLoader(FoodDataset dataset)
        {
            this.dataset = dataset ??
                throw new ArgumentNullException(nameof(dataset));
        }

        // Obliczanie liczby batchy
        public int GetBatchCount(string split, int batchSize)
        {
            if (batchSize <= 0)
                throw new ArgumentException(
                    "Batch size musi być większy od zera.");

            int sampleCount = dataset.LoadSamples(split).Count;

            return (int)Math.Ceiling(
                (double)sampleCount / batchSize);
        }

        // Wczytywanie batcha
        public (torch.Tensor Images, torch.Tensor Labels) LoadBatch(
            List<FoodSample> samples,
            int startIndex,
            int batchSize,
            int imageSize = 224,
            bool normalize = false,
            bool augmentation = false,
            SerializableRandom? random = null)
        {
            if (samples == null || samples.Count == 0)
                throw new ArgumentException(
                    "Lista próbek jest pusta.");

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

                    if (sample.Label < 0 ||
                        sample.Label >= ClassCount)
                    {
                        throw new InvalidOperationException(
                            $"Nieprawidłowa etykieta klasy: {sample.Label}. " +
                            $"Dozwolony zakres: 0-{ClassCount - 1}.");
                    }

                    var image = ImagePreprocessor.LoadImage(
                        sample.ImagePath,
                        imageSize,
                        imageSize,
                        normalize,
                        augmentation,
                        random);

                    imageTensors.Add(image);

                    labels[i] = sample.Label;
                }

                var images = torch.stack(
                    imageTensors.ToArray(), 0);

                try
                {
                    var labelTensor = torch.tensor(labels);

                    return (images, labelTensor);
                }
                catch
                {
                    images.Dispose();
                    throw;
                }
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


