using Projekt___testowanie_i_optymalizacja.Data;
using Projekt___testowanie_i_optymalizacja.Models;
using Projekt___testowanie_i_optymalizacja.Training;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using TorchSharp;
using static TorchSharp.torch;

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

            Console.WriteLine($"Normalize: {config.Normalize}");
            Console.WriteLine($"Augmentation: {config.Augmentation}");
            Console.WriteLine($"Dropout: {config.Dropout}");
            Console.WriteLine($"Transfer Learning: {config.TransferLearning}");

            config.Validate();

            if (!config.Architecture.Equals(
                "ResNet50",
                StringComparison.OrdinalIgnoreCase))
            {
                throw new NotSupportedException(
                    $"Architektura {config.Architecture} nie jest obsługiwana."
                );
            }

            torch.Device device;
            if (config.Device.Equals("CUDA", StringComparison.OrdinalIgnoreCase) ||
                config.Device.Equals("GPU", StringComparison.OrdinalIgnoreCase))
            {
                if (!torch.cuda.is_available())
                {
                    throw new NotSupportedException(
                        "Wybrano GPU/CUDA, ale TorchSharp nie wykrywa karty NVIDIA lub brakuje pakietu TorchSharp-cuda-windows."
                    );
                }
                device = torch.CUDA;
            }
            else
            {
                device = torch.CPU;
            }

            Console.WriteLine(
                $"\n---------- EKSPERYMENT: {config.ExperimentName} ----------"
            );

            Console.WriteLine($"Architektura: {config.Architecture}");
            Console.WriteLine($"Urządzenie: {config.Device}");
            Console.WriteLine($"Optymalizator: {config.Optimizer}");
            Console.WriteLine($"Learning Rate: {config.LearningRate}");
            Console.WriteLine($"Momentum: {config.Momentum}");
            Console.WriteLine($"Weight Decay: {config.WeightDecay}");
            Console.WriteLine($"Batch Size: {config.BatchSize}");
            Console.WriteLine($"Image Size: {config.ImageSize}");
            Console.WriteLine($"Epochs: {config.Epochs}");
            Console.WriteLine($"Data Version: {config.DataVersion}");
            Console.WriteLine($"Seed: {config.Seed}");

            var trainingSamples =
                dataset.LoadSamples("training");

            if (config.DataVersion.Equals("half", StringComparison.OrdinalIgnoreCase))
            {
                var rng = new Random(config.Seed);
                int halfCount = Math.Max(1, trainingSamples.Count / 2);
                trainingSamples = trainingSamples
                    .OrderBy(_ => rng.Next())
                    .Take(halfCount)
                    .ToList();

                Console.WriteLine($"Użyto podzbioru 'half': {trainingSamples.Count} próbek treningowych.");
            }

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

            torch.manual_seed(config.Seed);

            using var model = CreateModel(config, dataset.GetClassCount());
            model.to(device);


            // Folder eksperymentu
            string experimentPath = Path.Combine(
                resultsPath,
                config.ExperimentName
            );

            Directory.CreateDirectory(experimentPath);

            // CSV
            string csvPath = Path.Combine(
                experimentPath,
                "training_epochs.csv"
            );

            // Checkpointy
            string checkpointPath = Path.Combine(
                experimentPath,
                "checkpoints"
            );

            Directory.CreateDirectory(checkpointPath);

            // Trener
            var trainer = new ResNetTrainer(
                model,
                batchLoader,
                csvPath,
                checkpointPath,
                config
            );

            // Trening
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
        private torch.nn.Module<torch.Tensor, torch.Tensor> CreateModel(
            ExperimentConfig config,
            int numClasses)
        {
            return config.Architecture.ToLowerInvariant() switch
            {
                "resnet50" => new ResNet50(numClasses, config.Dropout),
                "resnet101" => new ResNet101(numClasses, config.Dropout),
                "vgg16" => new VGG16(numClasses, config.Dropout),
                "mobilenet" => new MobileNet(numClasses, config.Dropout),
                _ => throw new NotSupportedException(
                    $"Architektura {config.Architecture} nie jest obsługiwana."
                )
            };
        }
    }
}
