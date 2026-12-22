    namespace Projekt___testowanie_i_optymalizacja
{
    using System;
    using System.IO;
    using System.Collections.Generic;
    using System.Linq;
    using Projekt___testowanie_i_optymalizacja.Data;
    using Projekt___testowanie_i_optymalizacja.Models;
    using Projekt___testowanie_i_optymalizacja.Training;
    using System.Diagnostics;
    using TorchSharp;

    internal class Program
    {
        static List<FoodSample> GetBalancedSamples(
            List<FoodSample> samples)
        {
            Random random = new Random(42);

            return samples
                .GroupBy(s => s.Label)
                .SelectMany(group =>
                    group.OrderBy(x => random.Next()).Take(1))
                .ToList()
                .OrderBy(x => random.Next())
                .ToList();
        }

        static void Main(string[] args)
        {
            try
            {
                string datasetPath =
                    @"C:\Users\marty\source\repos\Projekt-CNN\Dataset";

                string projectPath =
                    Directory.GetParent(datasetPath)!.FullName;

                string csvPath = Path.Combine(
                    projectPath,
                    "results",
                    "training_epochs.csv"
                );

                var dataset = new FoodDataset(datasetPath);

                dataset.PrintStatistics();

                var trainingSamples =
                    dataset.LoadSamples("training");

                var validationSamples =
                    dataset.LoadSamples("validation");

                torch.manual_seed(42);

                using var model = new ResNet50(11);

                model.to(torch.CPU);

                var batchLoader =
                    new FoodBatchLoader(dataset);

                // Parametry testowe
                int batchSize = 2;
                int imageSize = 64;
                int epochs = 1;

                double learningRate = 0.001;

                // Pobranie zdjęć z każdej kategorii
                var trainTest =
                    GetBalancedSamples(trainingSamples);

                var validationTest =
                    GetBalancedSamples(validationSamples);

                Console.WriteLine("\n---------- KONFIGURACJA ----------");

                Console.WriteLine("Model: ResNet50");
                Console.WriteLine("Device: CPU");
                Console.WriteLine($"Batch size: {batchSize}");
                Console.WriteLine($"Image size: {imageSize}x{imageSize}");
                Console.WriteLine($"Epoki: {epochs}");
                Console.WriteLine($"Learning rate: {learningRate}");
                Console.WriteLine($"Zdjecia treningowe: {trainTest.Count}");
                Console.WriteLine($"Zdjecia walidacyjne: {validationTest.Count}");
                Console.WriteLine(
                    "Liczba kategorii treningowych: " +
                    trainTest.Select(x => x.Label)
                        .Distinct().Count());

                Console.WriteLine(
                    "Liczba kategorii walidacyjnych: " +
                    validationTest.Select(x => x.Label)
                        .Distinct().Count());

                // Utworzenie trenera
                var trainer = new ResNetTrainer(
                    model,
                    batchLoader,
                    csvPath,
                    batchSize: batchSize,
                    imageSize: imageSize,
                    learningRate: learningRate
                );

                // Uruchomienie treningu
                trainer.Train(
                    trainTest,
                    validationTest,
                    epochs,
                    "resnet50_balanced_test"
                );

                Console.WriteLine("---------- TEST ZAKONCZONY! ----------");
                Console.WriteLine($"\nRaport zapisany w: {csvPath}");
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
