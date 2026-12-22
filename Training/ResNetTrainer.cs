
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading;
using Projekt___testowanie_i_optymalizacja.Data;
using Projekt___testowanie_i_optymalizacja.Models;
using Projekt___testowanie_i_optymalizacja.Experiments;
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

        private readonly ExperimentConfig config;

        private readonly string csvPath;
        private readonly string checkpointPath;

        private readonly Random random;

        private volatile bool stopRequested = false;


        public ResNetTrainer(
            ResNet50 model,
            FoodBatchLoader batchLoader,
            string csvPath,
            string checkpointPath,
            ExperimentConfig config)
        {
            this.model = model;
            this.batchLoader = batchLoader;
            this.csvPath = csvPath;
            this.checkpointPath = checkpointPath;
            this.config = config;
            this.config.Validate();

            random = new Random(config.Seed);

            Directory.CreateDirectory(checkpointPath);

            optimizer = torch.optim.Adam(
                model.parameters(),
                lr: config.LearningRate
            );

            criterion = CrossEntropyLoss();

            PrepareCsv();
        }


        // zatrzymanie treningu
        public void RequestStop()
        {
            stopRequested = true;
        }

        // CSV

        private void PrepareCsv()
        {
            string? directory = Path.GetDirectoryName(csvPath);

            if (!string.IsNullOrEmpty(directory))
            {
                Directory.CreateDirectory(directory);
            }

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

        // checkpointy
        private void SaveCheckpoint(int epoch)
        {
            string finalPath = Path.Combine(
                checkpointPath,
                $"{config.ExperimentName}_epoch_{epoch:D2}.dat"
            );

            string tempPath = finalPath + ".tmp";

            try
            {
                model.save(tempPath);

                File.Move(
                    tempPath,
                    finalPath,
                    true
                );

                Console.WriteLine(
                    $"Checkpoint zapisany: {finalPath}"
                );
            }
            catch (Exception ex)
            {
                Console.WriteLine(
                    $"BLAD ZAPISU CHECKPOINTU: {ex.Message}"
                );

                if (File.Exists(tempPath))
                {
                    File.Delete(tempPath);
                }

                throw;
            }
        }

        // mieszanie danych
        private void Shuffle(List<FoodSample> samples)
        {
            for (int i = samples.Count - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);

                (samples[i], samples[j]) =
                    (samples[j], samples[i]);
            }
        }

        // trening jednej epoki

        private (double Loss, double Accuracy) TrainEpoch(
            List<FoodSample> samples)
        {

            if (samples == null || samples.Count == 0)
            {
                throw new ArgumentException(
                    "Zbiór treningowy jest pusty."
                );
            }

            model.train();

            double totalLoss = 0;
            int totalCorrect = 0;
            int totalSamples = 0;

            int batchCount = (int)Math.Ceiling(
                (double)samples.Count / config.BatchSize
            );

            for (int batchIndex = 0;
                 batchIndex < batchCount;
                 batchIndex++)
            {
                using var scope = torch.NewDisposeScope();

                int startIndex = batchIndex * config.BatchSize;

                int currentBatchSize = Math.Min(
                    config.BatchSize,
                    samples.Count - startIndex
                );

                var batch = batchLoader.LoadBatch(
                    samples,
                    startIndex,
                    config.BatchSize,
                    config.ImageSize,
                    normalize: config.Normalize
                );

                using var images = batch.Images;
                using var labels = batch.Labels;

                optimizer.zero_grad();

                using var predictions =
                    model.forward(images);

                using var loss =
                    criterion.call(predictions, labels);

                loss.backward();

                optimizer.step();

                totalLoss +=
                    loss.ToSingle() * currentBatchSize;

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
                        $"| Loss: {loss.ToSingle():F4}"
                    );
                }
            }

            return (
                totalLoss / totalSamples,
                (double)totalCorrect / totalSamples * 100.0
            );
        }

        // walidacja
        private (double Loss, double Accuracy) Evaluate(
            List<FoodSample> samples)
        {

            if (samples == null || samples.Count == 0)
            {
                throw new ArgumentException(
                    "Zbiór danych do ewaluacji jest pusty."
                );
            }

            model.eval();

            double totalLoss = 0;
            int totalCorrect = 0;
            int totalSamples = 0;

            using (torch.no_grad())
            {
                int batchCount = (int)Math.Ceiling(
                    (double)samples.Count / config.BatchSize
                );

                for (int batchIndex = 0;
                     batchIndex < batchCount;
                     batchIndex++)
                {
                    using var scope = torch.NewDisposeScope();

                    int startIndex = batchIndex * config.BatchSize;

                    int currentBatchSize = Math.Min(
                        config.BatchSize,
                        samples.Count - startIndex
                    );

                    var batch = batchLoader.LoadBatch(
                        samples,
                        startIndex,
                        config.BatchSize,
                        config.ImageSize,
                        normalize: config.Normalize
                    );

                    using var images = batch.Images;
                    using var labels = batch.Labels;

                    using var predictions =
                        model.forward(images);

                    using var loss =
                        criterion.call(predictions, labels);

                    totalLoss +=
                        loss.ToSingle() * currentBatchSize;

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

        // zapis wynikow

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
                config.Architecture,
                config.Device,
                epoch.ToString(CultureInfo.InvariantCulture),
                config.BatchSize.ToString(CultureInfo.InvariantCulture),
                config.ImageSize.ToString(CultureInfo.InvariantCulture),
                config.LearningRate.ToString(CultureInfo.InvariantCulture),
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

        // pelny trening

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
                    "Zbior treningowy lub walidacyjny jest pusty."
                );
            }

            Console.WriteLine("\n---------- TRAINING ----------");

            Stopwatch totalStopwatch =
                Stopwatch.StartNew();

            for (int epoch = 1; epoch <= epochs; epoch++)
            {
                if (stopRequested)
                {
                    Console.WriteLine(
                        "Trening zatrzymany."
                    );

                    break;
                }

                Console.WriteLine(
                    $"\n---------- EPOKA {epoch}/{epochs} ----------"
                );

                Stopwatch epochStopwatch =
                    Stopwatch.StartNew();

                Shuffle(trainingSamples);

                TrainEpoch(trainingSamples);

                Console.WriteLine(
                    "\nObliczanie Training Accuracy..."
                );

                var trainMetrics =
                    Evaluate(trainingSamples);

                Console.WriteLine(
                    "\nRozpoczynam walidacje..."
                );

                var valMetrics =
                    Evaluate(validationSamples);

                epochStopwatch.Stop();

                double seconds =
                    epochStopwatch.Elapsed.TotalSeconds;

                Console.WriteLine(
                    "\n---------- WYNIKI EPOKI ----------"
                );

                Console.WriteLine(
                    $"Training Loss: {trainMetrics.Loss:F4}"
                );

                Console.WriteLine(
                    $"Training Accuracy: {trainMetrics.Accuracy:F2}%"
                );

                Console.WriteLine(
                    $"Validation Loss: {valMetrics.Loss:F4}"
                );

                Console.WriteLine(
                    $"Validation Accuracy: {valMetrics.Accuracy:F2}%"
                );

                Console.WriteLine(
                    $"Czas epoki: {seconds:F2} s"
                );

                SaveResults(
                    experimentName,
                    epoch,
                    trainMetrics.Loss,
                    trainMetrics.Accuracy,
                    valMetrics.Loss,
                    valMetrics.Accuracy,
                    seconds
                );

                SaveCheckpoint(epoch);

                Console.WriteLine(
                    "Wyniki zapisane do CSV."
                );

                if (stopRequested)
                {
                    Console.WriteLine(
                        "Trening zatrzymany bezpiecznie po zakonczeniu epoki."
                    );

                    break;
                }
            }

            totalStopwatch.Stop();

            Console.WriteLine(
                "\n---------- KONIEC TRENINGU ----------"
            );

            Console.WriteLine(
                $"Calkowity czas: {totalStopwatch.Elapsed.TotalMinutes:F2} min"
            );
        }
    }
}

