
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
        private readonly dynamic optimizer;
        private readonly Loss<torch.Tensor, torch.Tensor, torch.Tensor> criterion;

        private readonly ExperimentConfig config;

        private readonly string csvPath;
        private readonly string checkpointPath;

        private readonly Random random;

        private volatile bool stopRequested = false;
        private double bestAccuracy = 0.0;

        private readonly string bestModelPath;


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
            bestModelPath = Path.Combine(
                Path.GetDirectoryName(checkpointPath)!,
                "best_model.dat"
            );
            this.config = config;
            this.config.Validate();

            random = new Random(config.Seed);

            Directory.CreateDirectory(checkpointPath);

            if (config.Optimizer.Equals("Adam", StringComparison.OrdinalIgnoreCase))
            {
                optimizer = torch.optim.Adam(
                    model.parameters(),
                    lr: config.LearningRate,
                    weight_decay: config.WeightDecay
                );
            }
            else if (config.Optimizer.Equals(
                "SGD",
                StringComparison.OrdinalIgnoreCase))
            {
                optimizer = torch.optim.SGD(
                    model.parameters(),
                    learningRate: config.LearningRate,
                    momentum: config.Momentum,
                    weight_decay: config.WeightDecay
                );
            }
            else
            {
                throw new NotSupportedException(
                    $"Nieobsługiwany optymalizator: {config.Optimizer}"
                );
            }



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
                    "experiment,architecture,device,optimizer,momentum,weight_decay,epoch,batch_size,image_size,learning_rate,train_loss,train_accuracy,val_loss,val_accuracy,train_seconds,val_seconds,epoch_seconds"
                    + Environment.NewLine
                );
            }
        }

        // checkpointy
        private void SaveCheckpoint(int epoch, double validationAccuracy)
        {


            string finalPath = Path.Combine(
                checkpointPath,
                $"epoch_{epoch:D4}"
            );

            string tempPath = finalPath + ".tmp";

            try
            {
                if (Directory.Exists(tempPath))
                {
                    Directory.Delete(tempPath, true);
                }

                Directory.CreateDirectory(tempPath);

                // Zapis wag ResNet50
                model.save(
                    Path.Combine(tempPath, "model.dat")
                );


                // Zapis metadanych
                var metadata = new CheckpointMetadata
                {
                    Epoch = epoch,
                    ExperimentName = config.ExperimentName,
                    Architecture = config.Architecture,
                    BatchSize = config.BatchSize,
                    ImageSize = config.ImageSize,
                    LearningRate = config.LearningRate,

                    Optimizer = config.Optimizer,
                    Momentum = config.Momentum,
                    WeightDecay = config.WeightDecay,

                    Normalize = config.Normalize,
                    Augmentation = config.Augmentation,
                    Dropout = config.Dropout,
                    Seed = config.Seed,
                    ValidationAccuracy = validationAccuracy,
                    DataVersion = config.DataVersion
                };

                string json = System.Text.Json.JsonSerializer.Serialize(
                    metadata,
                    new System.Text.Json.JsonSerializerOptions
                    {
                        WriteIndented = true
                    }
                );

                File.WriteAllText(
                    Path.Combine(tempPath, "metadata.json"),
                    json
                );

                // Znacznik kompletnego zapisu
                File.WriteAllText(
                    Path.Combine(tempPath, "complete.done"),
                    "OK"
                );

                // Przeniesienie kompletnego checkpointu
                if (Directory.Exists(finalPath))
                {
                    Directory.Delete(finalPath, true);
                }

                Directory.Move(tempPath, finalPath);

                Console.WriteLine(
                    $"Checkpoint zapisany: {finalPath}"
                );
            }
            catch (Exception ex)
            {
                Console.WriteLine(
                    $"BLAD ZAPISU CHECKPOINTU: {ex.Message}"
                );

                if (Directory.Exists(tempPath))
                {
                    Directory.Delete(tempPath, true);
                }

                throw;
            }
        }

        private void SaveBestModel()
        {
            model.save(bestModelPath);

            Console.WriteLine(
                $"Zapisano najlepszy model: {bestModelPath}"
            );
        }

        private int LoadLatestCheckpoint()
        {

            if (!Directory.Exists(checkpointPath))
                return 0;

            var checkpointDirectories = Directory.GetDirectories(
                checkpointPath,
                "epoch_*"
            );

            var validCheckpoints = new List<(
                string Path,
                CheckpointMetadata Metadata
            )>();

            foreach (string directory in checkpointDirectories)
            {
                string metadataPath = Path.Combine(
                    directory,
                    "metadata.json"
                );

                string completePath = Path.Combine(
                    directory,
                    "complete.done"
                );

                string modelPath = Path.Combine(
                    directory,
                    "model.dat"
                );


                if (!File.Exists(metadataPath) ||
                    !File.Exists(completePath) ||
                    !File.Exists(modelPath))
                {
                    continue;
                }

                try
                {
                    string json = File.ReadAllText(metadataPath);

                    var metadata =
                        System.Text.Json.JsonSerializer
                            .Deserialize<CheckpointMetadata>(json);

                    if (metadata != null)
                    {
                        validCheckpoints.Add((directory, metadata));
                    }
                }
                catch
                {
                    Console.WriteLine(
                        $"Pominięto uszkodzony checkpoint: {directory}"
                    );
                }
            }

            if (validCheckpoints.Count == 0)
            {
                Console.WriteLine(
                    "Nie znaleziono kompletnego checkpointu. Nowy trening."
                );

                return 0;
            }

            var latest = validCheckpoints
                .OrderByDescending(x => x.Metadata.Epoch)
                .First();

            var saved = latest.Metadata;


            // Sprawdzenie zgodności konfiguracji
            bool compatible =
                saved.Optimizer == config.Optimizer &&
                saved.Momentum == config.Momentum &&
                saved.WeightDecay == config.WeightDecay &&
                saved.ExperimentName == config.ExperimentName &&
                saved.Architecture == config.Architecture &&
                saved.BatchSize == config.BatchSize &&
                saved.ImageSize == config.ImageSize &&
                saved.LearningRate == config.LearningRate &&
                saved.Normalize == config.Normalize &&
                saved.Augmentation == config.Augmentation &&
                saved.Dropout == config.Dropout &&
                saved.Seed == config.Seed &&
                saved.DataVersion == config.DataVersion;

            if (!compatible)
            {
                throw new InvalidOperationException(
                    "Konfiguracja eksperymentu nie zgadza się " +
                    "z konfiguracją zapisaną w checkpointcie. " +
                    "Użyj osobnego ExperimentName dla nowego eksperymentu."
                );
            }

            Console.WriteLine(
                $"\nWczytywanie checkpointu: {latest.Path}"
            );

            // Wczytanie wag modelu
            model.load(
                Path.Combine(latest.Path, "model.dat")
            );


            bestAccuracy = validCheckpoints.Max(
                x => x.Metadata.ValidationAccuracy
            );

            Console.WriteLine(
                $"Przywrócono model. Ostatnia epoka: {saved.Epoch}"
            );

            Console.WriteLine(
                $"Najlepsza zapisana Validation Accuracy: {bestAccuracy:F2}%"
            );

            return saved.Epoch;
        }

        public void LoadBestModel()
        {
            if (!File.Exists(bestModelPath))
            {
                throw new FileNotFoundException(
                    "Nie znaleziono najlepszego modelu.",
                    bestModelPath
                );
            }

            model.load(bestModelPath);

            Console.WriteLine(
                "Wczytano najlepszy model."
            );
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
                throw new ArgumentException("Zbiór treningowy jest pusty.");

            model.train();

            double totalLoss = 0;
            int totalCorrect = 0;
            int totalSamples = 0;

            int batchCount = (int)Math.Ceiling(
                (double)samples.Count / config.BatchSize
            );

            for (int batchIndex = 0; batchIndex < batchCount; batchIndex++)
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
                    normalize: config.Normalize,
                    augmentation: config.Augmentation
                );

                using var images = batch.Images;
                using var labels = batch.Labels;

                optimizer.zero_grad();

                using var predictions = model.forward(images);

                using var loss = criterion.call(predictions, labels);

                loss.backward();

                optimizer.step();

                totalLoss += loss.ToSingle() * currentBatchSize;

                using var predictedLabels = predictions.argmax(1);
                using var correct = predictedLabels.eq(labels);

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
            double trainSeconds,
            double valSeconds)
        {
            double epochSeconds = trainSeconds + valSeconds;

            string line = string.Join(",",
                experiment,
                config.Architecture,
                config.Device,
                config.Optimizer,
                config.Momentum.ToString(CultureInfo.InvariantCulture),
                config.WeightDecay.ToString(CultureInfo.InvariantCulture),
                epoch.ToString(CultureInfo.InvariantCulture),
                config.BatchSize.ToString(CultureInfo.InvariantCulture),
                config.ImageSize.ToString(CultureInfo.InvariantCulture),
                config.LearningRate.ToString(CultureInfo.InvariantCulture),
                trainLoss.ToString("F4", CultureInfo.InvariantCulture),
                trainAccuracy.ToString("F2", CultureInfo.InvariantCulture),
                valLoss.ToString("F4", CultureInfo.InvariantCulture),
                valAccuracy.ToString("F2", CultureInfo.InvariantCulture),
                trainSeconds.ToString("F2", CultureInfo.InvariantCulture),
                valSeconds.ToString("F2", CultureInfo.InvariantCulture),
                epochSeconds.ToString("F2", CultureInfo.InvariantCulture)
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

            // Wznowienie treningu
            int lastCompletedEpoch = LoadLatestCheckpoint();

            Console.WriteLine(
                $"Ostatnia zakonczona epoka: {lastCompletedEpoch}"
            );

            Console.WriteLine(
                $"Docelowa liczba epok: {epochs}"
            );

            Console.WriteLine("\n---------- TRAINING ----------");

            Stopwatch totalStopwatch = Stopwatch.StartNew();

            for (int epoch = lastCompletedEpoch + 1;
                 epoch <= epochs;
                 epoch++)
            {
                {
                    if (stopRequested)
                    {
                        Console.WriteLine("Trening zatrzymany.");
                        break;
                    }

                    Console.WriteLine(
                        $"\n---------- EPOKA {epoch}/{epochs} ----------"
                    );

                    Shuffle(trainingSamples);

                    // trening
                    Stopwatch trainStopwatch = Stopwatch.StartNew();

                    var trainMetrics = TrainEpoch(trainingSamples);

                    trainStopwatch.Stop();

                    double trainSeconds =
                        trainStopwatch.Elapsed.TotalSeconds;

                    // walidacja
                    Stopwatch validationStopwatch = Stopwatch.StartNew();

                    var valMetrics = Evaluate(validationSamples);

                    validationStopwatch.Stop();

                    double valSeconds =
                        validationStopwatch.Elapsed.TotalSeconds;

                    double epochSeconds = trainSeconds + valSeconds;

                    // naj dokladnosc
                    if (valMetrics.Accuracy > bestAccuracy)
                    {
                        bestAccuracy = valMetrics.Accuracy;

                        SaveBestModel();
                    }

                    // wyniki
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
                        $"Training Time: {trainSeconds:F2} s"
                    );

                    Console.WriteLine(
                        $"Validation Time: {valSeconds:F2} s"
                    );

                    Console.WriteLine(
                        $"Czas epoki: {epochSeconds:F2} s"
                    );

                    Console.WriteLine(
                        $"Najlepsza Validation Accuracy: {bestAccuracy:F2}%"
                    );

                    // zapis wynikow
                    SaveResults(
                        experimentName,
                        epoch,
                        trainMetrics.Loss,
                        trainMetrics.Accuracy,
                        valMetrics.Loss,
                        valMetrics.Accuracy,
                        trainSeconds,
                        valSeconds
                    );

                    // checkpoint
                    SaveCheckpoint(epoch, valMetrics.Accuracy);

                    Console.WriteLine(
                        "Wyniki zapisane do CSV."
                    );

                    if (stopRequested)
                    {
                        Console.WriteLine(
                            "Trening zatrzymany po zakonczeniu epoki."
                        );

                        break;
                    }
                }

            }

            totalStopwatch.Stop();

            Console.WriteLine(
                "\n---------- KONIEC TRENINGU ----------"
            );

            Console.WriteLine(
                $"Calkowity czas: {totalStopwatch.Elapsed.TotalMinutes:F2} min"
            );

            Console.WriteLine(
                $"Najlepsza Validation Accuracy: {bestAccuracy:F2}%"
            );
        }
    }
}

