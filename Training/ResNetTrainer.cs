
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using Projekt___testowanie_i_optymalizacja.Data;
using Projekt___testowanie_i_optymalizacja.Models;
using TorchSharp;
using static TorchSharp.torch.nn;

namespace Projekt___testowanie_i_optymalizacja.Training
{
    public class ResNetTrainer
    {
        private readonly ResNet50 model;
        private readonly FoodBatchLoader batchLoader;
        private readonly torch.optim.Optimizer optimizer;
        private readonly Loss<torch.Tensor, torch.Tensor, torch.Tensor> criterion;

        private readonly int batchSize;
        private readonly int imageSize;
        private readonly double learningRate;
        private readonly string csvPath;

        private readonly Random random = new Random(42);

        public ResNetTrainer(
            ResNet50 model,
            FoodBatchLoader batchLoader,
            string csvPath,
            int batchSize = 2,
            int imageSize = 64,
            double learningRate = 0.001)
        {
            this.model = model;
            this.batchLoader = batchLoader;
            this.csvPath = csvPath;
            this.batchSize = batchSize;
            this.imageSize = imageSize;
            this.learningRate = learningRate;

            optimizer = torch.optim.Adam(
                model.parameters(),
                lr: learningRate
            );

            criterion = CrossEntropyLoss();

            PrepareCsv();
        }

        // Przygotowanie pliku CSV
        private void PrepareCsv()
        {
            string? directory = Path.GetDirectoryName(csvPath);

            if (!string.IsNullOrEmpty(directory))
                Directory.CreateDirectory(directory);

            if (!File.Exists(csvPath) ||
    new FileInfo(csvPath).Length == 0)
            {
                File.WriteAllText(
                    csvPath,
                    "experiment,architecture,device,epoch,batch_size,image_size,learning_rate,train_loss,train_accuracy,val_loss,val_accuracy,epoch_seconds"
                    + Environment.NewLine
                );
            }
        }

        // Mieszanie danych
        private void Shuffle(List<FoodSample> samples)
        {
            for (int i = samples.Count - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);

                (samples[i], samples[j]) =
                    (samples[j], samples[i]);
            }
        }

        // Trening jednej epoki
        private (double Loss, double Accuracy) TrainEpoch(
            List<FoodSample> samples)
        {
            model.train();

            double totalLoss = 0;
            int totalCorrect = 0;
            int totalSamples = 0;

            int batchCount = (int)Math.Ceiling(
                (double)samples.Count / batchSize);

            for (int batchIndex = 0;
                 batchIndex < batchCount;
                 batchIndex++)
            {
                using var scope = torch.NewDisposeScope();

                int startIndex = batchIndex * batchSize;

                int currentBatchSize = Math.Min(
                    batchSize,
                    samples.Count - startIndex);

                var batch = batchLoader.LoadBatch(
                    samples,
                    startIndex,
                    batchSize,
                    imageSize,
                    normalize: false
                );

                using var images = batch.Images;
                using var labels = batch.Labels;

                optimizer.zero_grad();

                using var predictions = model.forward(images);

                using var loss = criterion.call(
                    predictions,
                    labels
                );

                loss.backward();

                optimizer.step();

                totalLoss += loss.ToSingle() * currentBatchSize;

                using var predictedLabels =
                    predictions.argmax(1);

                using var correct =
                    predictedLabels.eq(labels);

                totalCorrect += correct.sum().ToInt32();

                totalSamples += currentBatchSize;

                if ((batchIndex + 1) % 50 == 0 ||
                    batchIndex + 1 == batchCount)
                {
                    Console.WriteLine(
                        $"Trening: batch {batchIndex + 1}/{batchCount} " +
                        $"| Loss: {loss.ToSingle():F4}");
                }
            }

            return (
                totalLoss / totalSamples,
                (double)totalCorrect / totalSamples * 100.0
            );
        }

        // Walidacja modelu
        private (double Loss, double Accuracy) Evaluate(
            List<FoodSample> samples)
        {
            model.eval();

            double totalLoss = 0;
            int totalCorrect = 0;
            int totalSamples = 0;

            using (torch.no_grad())
            {
                int batchCount = (int)Math.Ceiling(
                    (double)samples.Count / batchSize);

                for (int batchIndex = 0;
                     batchIndex < batchCount;
                     batchIndex++)
                {
                    using var scope = torch.NewDisposeScope();

                    int startIndex = batchIndex * batchSize;

                    int currentBatchSize = Math.Min(
                        batchSize,
                        samples.Count - startIndex);

                    var batch = batchLoader.LoadBatch(
                        samples,
                        startIndex,
                        batchSize,
                        imageSize,
                        normalize: false
                    );

                    using var images = batch.Images;
                    using var labels = batch.Labels;

                    using var predictions = model.forward(images);

                    using var loss = criterion.call(
                        predictions,
                        labels
                    );

                    totalLoss += loss.ToSingle() * currentBatchSize;

                    using var predictedLabels =
                        predictions.argmax(1);

                    using var correct =
                        predictedLabels.eq(labels);

                    totalCorrect += correct.sum().ToInt32();

                    totalSamples += currentBatchSize;
                }
            }

            return (
                totalLoss / totalSamples,
                (double)totalCorrect / totalSamples * 100.0
            );
        }

        // Zapisywanie wynikow do CSV
        private void SaveResults(
            string experiment,
            int epoch,
            double trainLoss,
            double trainAccuracy,
            double valLoss,
            double valAccuracy,
            double seconds)
        {
            string line = string.Join(",",
                experiment,
                "ResNet50",
                "CPU",
                epoch.ToString(CultureInfo.InvariantCulture),
                batchSize.ToString(CultureInfo.InvariantCulture),
                imageSize.ToString(CultureInfo.InvariantCulture),
                learningRate.ToString(CultureInfo.InvariantCulture),
                trainLoss.ToString("F4", CultureInfo.InvariantCulture),
                trainAccuracy.ToString("F2", CultureInfo.InvariantCulture),
                valLoss.ToString("F4", CultureInfo.InvariantCulture),
                valAccuracy.ToString("F2", CultureInfo.InvariantCulture),
                seconds.ToString("F2", CultureInfo.InvariantCulture)
            );

            File.AppendAllText(
                csvPath,
                line + Environment.NewLine
            );
        }

        // Pelny trening
        public void Train(
            List<FoodSample> trainingSamples,
            List<FoodSample> validationSamples,
            int epochs,
            string experimentName)
        {
            if (trainingSamples.Count == 0 ||
                validationSamples.Count == 0)
            {
                throw new Exception(
                    "Zbior treningowy lub walidacyjny jest pusty.");
            }

            Console.WriteLine("\n---------- TRAINING ----------");

            Stopwatch totalStopwatch = Stopwatch.StartNew();

            for (int epoch = 1; epoch <= epochs; epoch++)
            {
                Console.WriteLine(
                    $"\n---------- EPOKA {epoch}/{epochs} ----------");

                Stopwatch epochStopwatch = Stopwatch.StartNew();

                Shuffle(trainingSamples);

                var trainMetrics = TrainEpoch(trainingSamples);

                Console.WriteLine("\nRozpoczynam walidacje...");

                var valMetrics = Evaluate(validationSamples);

                epochStopwatch.Stop();

                double seconds =
                    epochStopwatch.Elapsed.TotalSeconds;

                Console.WriteLine("\n---------- WYNIKI EPOKI ----------");

                Console.WriteLine(
                    $"Training Loss: {trainMetrics.Loss:F4}");

                Console.WriteLine(
                    $"Training Accuracy: {trainMetrics.Accuracy:F2}%");

                Console.WriteLine(
                    $"Validation Loss: {valMetrics.Loss:F4}");

                Console.WriteLine(
                    $"Validation Accuracy: {valMetrics.Accuracy:F2}%");

                Console.WriteLine(
                    $"Czas epoki: {seconds:F2} s");

                SaveResults(
                    experimentName,
                    epoch,
                    trainMetrics.Loss,
                    trainMetrics.Accuracy,
                    valMetrics.Loss,
                    valMetrics.Accuracy,
                    seconds
                );

                Console.WriteLine("Wyniki zapisane do CSV.");
            }

            totalStopwatch.Stop();

            Console.WriteLine("\n---------- KONIEC TRENINGU ----------");

            Console.WriteLine(
                $"Calkowity czas: {totalStopwatch.Elapsed.TotalMinutes:F2} min");
        }
    }
}
