
    using Projekt___testowanie_i_optymalizacja.Data;
    using Projekt___testowanie_i_optymalizacja.Experiments;
    using Projekt___testowanie_i_optymalizacja.Models;
    using System;
    using System.Collections.Generic;
    using System.Diagnostics;
    using System.Globalization;
    using System.IO;
    using System.Linq;
    using System.Threading;
    using TorchSharp;
using static TorchSharp.torch;
    using static TorchSharp.torch.nn;


    namespace Projekt___testowanie_i_optymalizacja.Training
    {
        public class ResNetTrainer
        {
            private const int ClassCount = 11;
            private readonly torch.nn.Module<torch.Tensor, torch.Tensor> model;
            private readonly torch.Device device;
            private readonly FoodBatchLoader batchLoader;
            private readonly dynamic optimizer;
            private readonly Loss<torch.Tensor, torch.Tensor, torch.Tensor> criterion;


            private readonly ExperimentConfig config;

            private readonly string csvPath;
            private readonly string checkpointPath;

            private readonly SerializableRandom random;

            private volatile bool stopRequested = false;
            private double bestAccuracy = 0.0;

            private readonly string bestModelPath;

            private class EvaluationMetrics
            {
                public double Loss { get; set; }
                public double Accuracy { get; set; }
                public double Precision { get; set; }
                public double Recall { get; set; }
                public double F1Score { get; set; }

                public long[,] ConfusionMatrix { get; set; } = new long[ClassCount, ClassCount];
            }


            public ResNetTrainer(
                torch.nn.Module<torch.Tensor, torch.Tensor> model,
                FoodBatchLoader batchLoader,
                string csvPath,
                string checkpointPath,
                ExperimentConfig config)
            {
                this.model = model;
                device = (config.Device.Equals("CUDA", StringComparison.OrdinalIgnoreCase) ||
                        config.Device.Equals("GPU", StringComparison.OrdinalIgnoreCase))
                    ? torch.CUDA
                    : torch.CPU;
                this.model.to(device);

                this.batchLoader = batchLoader;
                this.csvPath = csvPath;
                this.checkpointPath = checkpointPath;
                bestModelPath = Path.Combine(
                    checkpointPath,
                    "best_model.dat"
                );
                this.config = config;
                this.config.Validate();

                random = new SerializableRandom(config.Seed);

                Directory.CreateDirectory(checkpointPath);

                if (config.TransferLearning)
                {
                    Console.WriteLine("Tryb Transfer Learning: zamrażanie warstw ekstraktora cech (features).");
                    foreach (var (name, param) in model.named_parameters())
                    {
                        if (!name.Contains("classifier") && !name.Contains("fc"))
                        {
                            param.requires_grad = false;
                        }
                    }
                }

                var trainableParams = model.parameters().Where(p => p.requires_grad);


                if (config.Optimizer.Equals("Adam", StringComparison.OrdinalIgnoreCase))
                {
                    optimizer = torch.optim.Adam(
                        trainableParams,
                        lr: config.LearningRate,
                        weight_decay: config.WeightDecay
                    );

                }
                else if (config.Optimizer.Equals(
                    "SGD",
                    StringComparison.OrdinalIgnoreCase))
                {
                    optimizer = torch.optim.SGD(
                        trainableParams,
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

                Console.WriteLine(optimizer.GetType().FullName);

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
                    File.WriteAllText(csvPath,
                        "experiment,architecture,device,optimizer,momentum,weight_decay,epoch,batch_size,image_size,learning_rate,train_loss,train_accuracy,val_loss,val_accuracy,val_precision,val_recall,val_f1,train_seconds,val_seconds,epoch_seconds"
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
                        Epochs = config.Epochs,

                        ExperimentName = config.ExperimentName,
                        Architecture = config.Architecture,

                        Device = config.Device,
                        NumClasses = ClassCount,
                        TransferLearning = config.TransferLearning,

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
                        RandomState = random.State,

                        ValidationAccuracy = validationAccuracy,
                        DataVersion = config.DataVersion,

                        SavedAt = DateTime.UtcNow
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
                    string metadataPath = Path.Combine(directory, "metadata.json");
                    string completePath = Path.Combine(directory, "complete.done");
                    string modelPath = Path.Combine(directory, "model.dat");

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
                            validCheckpoints.Add((directory, metadata));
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

                // DIAGNOSTYKA
                Console.WriteLine("\n---------- CHECKPOINT ----------");
                Console.WriteLine($"Eksperyment: {saved.ExperimentName}");
                Console.WriteLine($"Epoka: {saved.Epoch}");
                Console.WriteLine($"Liczba epok: {saved.Epochs}");
                Console.WriteLine($"Validation Accuracy: {saved.ValidationAccuracy:F2}%");
                Console.WriteLine("-------------------------------");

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
                    saved.DataVersion == config.DataVersion &&
                    saved.TransferLearning == config.TransferLearning &&
                    saved.Device == config.Device &&
                    saved.NumClasses == ClassCount &&
                    (saved.Epochs == 0 || saved.Epochs == config.Epochs);

                if (!compatible)
                {
                    Console.WriteLine("\n---------- RÓŻNICE KONFIGURACJI ----------");

                    void Check(string name, object savedValue, object currentValue)
                    {
                        if (!Equals(savedValue, currentValue))
                        {
                            Console.WriteLine(
                                $"{name}: zapisano = {savedValue}, " +
                                $"aktualnie = {currentValue}"
                            );
                        }
                    }

                    Check("ExperimentName", saved.ExperimentName, config.ExperimentName);
                    Check("Architecture", saved.Architecture, config.Architecture);
                    Check("Device", saved.Device, config.Device);
                    Check("Optimizer", saved.Optimizer, config.Optimizer);
                    Check("Momentum", saved.Momentum, config.Momentum);
                    Check("WeightDecay", saved.WeightDecay, config.WeightDecay);
                    Check("BatchSize", saved.BatchSize, config.BatchSize);
                    Check("ImageSize", saved.ImageSize, config.ImageSize);
                    Check("LearningRate", saved.LearningRate, config.LearningRate);
                    Check("Epochs", saved.Epochs, config.Epochs);
                    Check("Normalize", saved.Normalize, config.Normalize);
                    Check("Augmentation", saved.Augmentation, config.Augmentation);
                    Check("Dropout", saved.Dropout, config.Dropout);
                    Check("Seed", saved.Seed, config.Seed);
                    Check("DataVersion", saved.DataVersion, config.DataVersion);
                    Check("TransferLearning", saved.TransferLearning, config.TransferLearning);
                    Check("NumClasses", saved.NumClasses, ClassCount);

                    throw new InvalidOperationException(
                        "Konfiguracja eksperymentu nie zgadza się z checkpointem."
                    );
                }

                Console.WriteLine($"\nWczytywanie checkpointu: {latest.Path}");

                model.load(
                    Path.Combine(latest.Path, "model.dat")
                );

                if (saved.RandomState != 0)
                {
                    random.State = saved.RandomState;
                    Console.WriteLine("Przywrócono stan generatora losowego.");
                }
                else
                {
                    Console.WriteLine(
                        "UWAGA: Checkpoint nie zawiera stanu generatora."
                    );
                }

                bestAccuracy = validCheckpoints
                    .Max(x => x.Metadata.ValidationAccuracy);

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
                        augmentation: config.Augmentation,
                        random: random
                    );

                    using var images = batch.Images.to(this.device);
                    using var labels = batch.Labels.to(this.device);

                    optimizer.zero_grad();

                    using var predictions = model.forward(images);

                    if (predictions.shape[1] != ClassCount)
                    {
                        throw new InvalidOperationException(
                            $"Model zwraca {predictions.shape[1]} klas, " +
                            $"a oczekiwano {ClassCount}."
                        );
                    }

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
            private EvaluationMetrics Evaluate(
                List<FoodSample> samples)
            {
                if (samples == null || samples.Count == 0)
                {
                    throw new ArgumentException(
                        "Zbior danych do ewaluacji jest pusty.");
                }

                model.eval();

                int classCount = ClassCount;

                var metrics = new EvaluationMetrics();

                double totalLoss = 0;
                int totalCorrect = 0;
                int totalSamples = 0;

                using (torch.no_grad())
                {
                    int batchCount = (int)Math.Ceiling(
                        (double)samples.Count / config.BatchSize);

                    for (int batchIndex = 0;
                         batchIndex < batchCount;
                         batchIndex++)
                    {
                        using var scope = torch.NewDisposeScope();

                        int startIndex = batchIndex * config.BatchSize;

                        int currentBatchSize = Math.Min(
                            config.BatchSize,
                            samples.Count - startIndex);

                        var batch = batchLoader.LoadBatch(
                            samples,
                            startIndex,
                            config.BatchSize,
                            config.ImageSize,
                            normalize: config.Normalize,
                            augmentation: false
                        );

                        using var images = batch.Images.to(this.device);
                        using var labels = batch.Labels.to(this.device);

                        using var predictions = model.forward(images);

                        if (predictions.shape[1] != ClassCount)
                        {
                            throw new InvalidOperationException(
                                $"Model zwraca {predictions.shape[1]} klas, " +
                                $"a oczekiwano {ClassCount}."
                            );
                        }

                        using var loss = criterion.call(
                            predictions,
                            labels);

                        totalLoss +=
                            loss.ToSingle() * currentBatchSize;

                        using var predictedLabels =
                            predictions.argmax(1);

                        using var predictedCpu = predictedLabels.cpu();
                        using var actualCpu = labels.cpu();

                        long[] predictedArray =
                            predictedCpu.data<long>().ToArray();

                        long[] actualArray =
                            actualCpu.data<long>().ToArray();

                        for (int i = 0; i < currentBatchSize; i++)
                        {
                            int predicted = (int)predictedArray[i];
                            int actual = (int)actualArray[i];

                            if (actual < 0 || actual >= classCount ||
                                predicted < 0 || predicted >= classCount)
                            {
                                throw new InvalidOperationException(
                                    "Nieprawidłowa etykieta klasy.");
                            }

                            metrics.ConfusionMatrix[actual, predicted]++;

                            if (actual == predicted)
                                totalCorrect++;
                        }

                        totalSamples += currentBatchSize;
                    }
                }

                metrics.Loss = totalLoss / totalSamples;

                metrics.Accuracy =
                    (double)totalCorrect / totalSamples * 100.0;

                // Obliczanie Precision, Recall i F1 dla każdej klasy.
                double precisionSum = 0;
                double recallSum = 0;
                double f1Sum = 0;

                for (int c = 0; c < classCount; c++)
                {
                    long truePositive = metrics.ConfusionMatrix[c, c];

                    long falsePositive = 0;
                    long falseNegative = 0;

                    for (int j = 0; j < classCount; j++)
                    {
                        if (j != c)
                        {
                            falsePositive +=
                                metrics.ConfusionMatrix[j, c];

                            falseNegative +=
                                metrics.ConfusionMatrix[c, j];
                        }
                    }

                    double precision =
                        truePositive + falsePositive == 0
                        ? 0
                        : (double)truePositive /
                          (truePositive + falsePositive);

                    double recall =
                        truePositive + falseNegative == 0
                        ? 0
                        : (double)truePositive /
                          (truePositive + falseNegative);

                    double f1 =
                        precision + recall == 0
                        ? 0
                        : 2 * precision * recall /
                          (precision + recall);

                    precisionSum += precision;
                    recallSum += recall;
                    f1Sum += f1;
                }

                // Macro average dla 11 klas.
                metrics.Precision = precisionSum / classCount;
                metrics.Recall = recallSum / classCount;
                metrics.F1Score = f1Sum / classCount;

                return metrics;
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
                double valSeconds,
                double valPrecision,
                double valRecall,
                double valF1)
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
                    valPrecision.ToString("F4", CultureInfo.InvariantCulture),
                    valRecall.ToString("F4", CultureInfo.InvariantCulture),
                    valF1.ToString("F4", CultureInfo.InvariantCulture),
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

                if (experimentName != config.ExperimentName)
                {
                    throw new ArgumentException(
                        "Nazwa eksperymentu nie zgadza się z konfiguracją."
                    );
                }

                if (epochs <= 0)
                {
                    throw new ArgumentException(
                        "Liczba epok musi być większa od zera."
                    );
                }

                if (trainingSamples == null || trainingSamples.Count == 0 ||
                    validationSamples == null || validationSamples.Count == 0)
                {
                    throw new ArgumentException(
                        "Zbiór treningowy lub walidacyjny jest pusty."
                    );
                }

                // Wznowienie treningu
                int lastCompletedEpoch = LoadLatestCheckpoint();

                if (lastCompletedEpoch >= epochs)
                {
                    Console.WriteLine(
                        "Trening osiągnął już docelową liczbę epok."
                    );

                    return;
                }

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

                        string confusionMatrixPath = Path.Combine(checkpointPath,
                            $"confusion_matrix_epoch_{epoch:D4}.csv"
                        );

                        SaveConfusionMatrix(
                            valMetrics,
                            confusionMatrixPath
                        );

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

                        Console.WriteLine(
                            $"Validation Precision (Macro): {valMetrics.Precision * 100:F2}%"
                        );

                        Console.WriteLine(
                            $"Validation Recall (Macro): {valMetrics.Recall * 100:F2}%"
                        );

                        Console.WriteLine(
                            $"Validation F1-Score (Macro): {valMetrics.F1Score * 100:F2}%"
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
                            valSeconds,
                            valMetrics.Precision,
                            valMetrics.Recall,
                            valMetrics.F1Score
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


            private void SaveConfusionMatrix(
                EvaluationMetrics metrics,
                string fileName)
            {
                int classCount = metrics.ConfusionMatrix.GetLength(0);

                using var writer = new StreamWriter(fileName);

                writer.Write("Actual/Predicted");

                for (int i = 0; i < classCount; i++)
                {
                    writer.Write($",Class_{i}");
                }

                writer.WriteLine();

                for (int i = 0; i < classCount; i++)
                {
                    writer.Write($"Class_{i}");

                    for (int j = 0; j < classCount; j++)
                    {
                        writer.Write(
                            $",{metrics.ConfusionMatrix[i, j]}");
                    }

                    writer.WriteLine();
                }
            }

        }
    }

