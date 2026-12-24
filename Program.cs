    namespace Projekt___testowanie_i_optymalizacja
{
    using System;
    using System.IO;
    using System.Collections.Generic;
    using System.Linq;
    using Projekt___testowanie_i_optymalizacja.Data;
    using Projekt___testowanie_i_optymalizacja.Models;
    using Projekt___testowanie_i_optymalizacja.Training;
    using Projekt___testowanie_i_optymalizacja.Experiments;
    using System.Diagnostics;
    using TorchSharp;

    internal class Program
    {
        static void Main(string[] args)
        {
            try
            {
                string datasetPath =
                    @"C:\Users\marty\source\repos\Projekt-CNN\Dataset";

                string projectPath =
                    Directory.GetParent(datasetPath)!.FullName;

                string resultsPath =
                    Path.Combine(projectPath, "Results");

                // Wczytanie zbioru danych
                var dataset = new FoodDataset(datasetPath);

                dataset.PrintStatistics();

                // Przygotowanie loadera
                var batchLoader =
                    new FoodBatchLoader(dataset);

                // Konfiguracja eksperymentów
                var experiments = new List<ExperimentConfig>
                {
                    // Eksperyment 1 - baseline
                    new ExperimentConfig
                    {
                        ExperimentName = "resnet50_baseline_cpu",
                        Architecture = "ResNet50",
                        Device = "CPU",
                        BatchSize = 1,
                        ImageSize = 64,
                        Epochs = 4,
                        LearningRate = 0.001,
                        Normalize = false,
                        Augmentation = false,
                        Dropout = 0.0,
                        TransferLearning = false
                    },

                    // Eksperyment 2 - normalizacja
                    new ExperimentConfig
                    {
                        ExperimentName = "resnet50_normalization",
                        Architecture = "ResNet50",
                        Device = "CPU",
                        BatchSize = 1,
                        ImageSize = 64,
                        Epochs = 4,
                        LearningRate = 0.001,
                        Normalize = true,
                        Augmentation = false,
                        Dropout = 0.0,
                        TransferLearning = false
                    },

                    // Eksperyment 3 - augmentacja
                    new ExperimentConfig
                    {
                        ExperimentName = "resnet50_augmentation",
                        Architecture = "ResNet50",
                        Device = "CPU",
                        BatchSize = 1,
                        ImageSize = 64,
                        Epochs = 4,
                        LearningRate = 0.001,
                        Normalize = false,
                        Augmentation = true,
                        Dropout = 0.0,
                        Seed = 42
                    },

                    // Eksperyment 4 - bez Dropout
                    new ExperimentConfig
                    {
                        ExperimentName = "resnet50_dropout_0",
                        Architecture = "ResNet50",
                        Device = "CPU",
                        BatchSize = 4,
                        ImageSize = 96,
                        Epochs = 4,
                        LearningRate = 0.001,
                        Normalize = true,
                        Augmentation = false,
                        Dropout = 0.0,
                        Seed = 42
                    },

                    // Eksperyment 5 - Dropout 0.3
                    new ExperimentConfig
                    {
                        ExperimentName = "resnet50_dropout_03",
                        Architecture = "ResNet50",
                        Device = "CPU",
                        BatchSize = 4,
                        ImageSize = 96,
                        Epochs = 4,
                        LearningRate = 0.001,
                        Normalize = true,
                        Augmentation = false,
                        Dropout = 0.3,
                        Seed = 42
                    }

                };

                Console.WriteLine(
                    "\n---------- LISTA EKSPERYMENTOW ----------"
                );

                foreach (var experiment in experiments)
                {
                    Console.WriteLine(
                        $"{experiment.ExperimentName} | " +
                        $"{experiment.Architecture} | " +
                        $"{experiment.Device} | " +
                        $"Batch: {experiment.BatchSize} | " +
                        $"Image: {experiment.ImageSize}"
                    );
                }

                // Uruchomienie eksperymentow
                var runner = new ExperimentRunner(
                    dataset,
                    batchLoader,
                    resultsPath
                );

                runner.RunAll(experiments);

                Console.WriteLine(
                    "\n---------- WSZYSTKIE EKSPERYMENTY ZAKONCZONE ----------"
                );
            }
            catch (Exception ex)
            {
                Console.WriteLine("\nBLAD:");
                Console.WriteLine(ex);
            }

            Console.WriteLine("\nNacisnij dowolny klawisz...");
            Console.ReadKey();
        }
    }
}
