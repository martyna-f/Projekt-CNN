using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.IO;
using Projekt___testowanie_i_optymalizacja.Data;
using Projekt___testowanie_i_optymalizacja.Models;
using Projekt___testowanie_i_optymalizacja.Training;
using TorchSharp;

namespace Projekt___testowanie_i_optymalizacja.Experiments
{
    public class ExperimentRunner
    {
        private readonly FoodDataset dataset;
        private readonly FoodBatchLoader batchLoader;
        private readonly string resultsPath;

        public ExperimentRunner(
            FoodDataset dataset,
            FoodBatchLoader batchLoader,
            string resultsPath)
        {
            this.dataset = dataset;
            this.batchLoader = batchLoader;
            this.resultsPath = resultsPath;

            Directory.CreateDirectory(resultsPath);
        }

        public void Run(ExperimentConfig config)
        {
            config.Validate();

            // Sprawdzenie obsługiwanej architektury
            if (!config.Architecture.Equals(
                "ResNet50",
                StringComparison.OrdinalIgnoreCase))
            {
                throw new NotSupportedException(
                    $"Architektura {config.Architecture} nie jest jeszcze obsługiwana."
                );
            }

            // Na obecnym etapie obsługujemy CPU
            if (!config.Device.Equals(
                "CPU",
                StringComparison.OrdinalIgnoreCase))
            {
                throw new NotSupportedException(
                    "GPU nie jest jeszcze skonfigurowane. " +
                    "Aktualnie dostępny jest CPU."
                );
            }

            Console.WriteLine(
                $"\n---------- EKSPERYMENT: {config.ExperimentName} ----------"
            );

            Console.WriteLine(
                $"Architektura: {config.Architecture}"
            );

            Console.WriteLine(
                $"Urządzenie: {config.Device}"
            );

            Console.WriteLine(
                $"Batch Size: {config.BatchSize}"
            );

            Console.WriteLine(
                $"Image Size: {config.ImageSize}"
            );

            Console.WriteLine(
                $"Epochs: {config.Epochs}"
            );

            Console.WriteLine(
                $"Learning Rate: {config.LearningRate}"
            );

            Console.WriteLine(
                $"Seed: {config.Seed}"
            );

            // Wczytanie danych
            var trainingSamples =
                dataset.LoadSamples("training");

            var validationSamples =
                dataset.LoadSamples("validation");

            if (trainingSamples.Count == 0 ||
                validationSamples.Count == 0)
            {
                throw new Exception(
                    "Zbiór treningowy lub walidacyjny jest pusty."
                );
            }

            Console.WriteLine(
                $"\nTraining samples: {trainingSamples.Count}"
            );

            Console.WriteLine(
                $"Validation samples: {validationSamples.Count}"
            );

            // Ustawienie ziarna losowości
            torch.manual_seed(config.Seed);

            // Utworzenie modelu
            using var model = new ResNet50(
                dataset.GetClassCount(),
                config.Dropout
            );



            model.to(torch.CPU);

            // Ścieżki wyników
            // Osobny folder dla każdego eksperymentu
            string experimentPath = Path.Combine(
                resultsPath,
                config.ExperimentName
            );

            Directory.CreateDirectory(experimentPath);

            // Plik wyników
            string csvPath = Path.Combine(
                experimentPath,
                "training_epochs.csv"
            );

            // Folder checkpointów
            string checkpointPath = Path.Combine(
                experimentPath,
                "checkpoints"
            );

            Directory.CreateDirectory(checkpointPath);


            // Utworzenie trenera
            var trainer = new ResNetTrainer(
                model,
                batchLoader,
                csvPath,
                checkpointPath,
                config
            );

            // Uruchomienie treningu
            trainer.Train(
                trainingSamples,
                validationSamples,
                config.Epochs,
                config.ExperimentName
            );

            Console.WriteLine(
                $"\n---------- ZAKOŃCZONO: {config.ExperimentName} ----------"
            );
        }

        public void RunAll(
            List<ExperimentConfig> experiments)
        {
            if (experiments == null || experiments.Count == 0)
            {
                throw new ArgumentException(
                    "Lista eksperymentów jest pusta."
                );
            }

            foreach (var experiment in experiments)
            {
                Run(experiment);
            }
        }
    }
}
