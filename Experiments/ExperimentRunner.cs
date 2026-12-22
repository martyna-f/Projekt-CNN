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

            Console.WriteLine(
                $"\n---------- EKSPERYMENT: {config.ExperimentName} ----------"
            );

            var trainingSamples =
                dataset.LoadSamples("training");

            var validationSamples =
                dataset.LoadSamples("validation");

            torch.manual_seed(42);

            using var model =
                new ResNet50(dataset.GetClassCount());

            model.to(torch.CPU);

            string csvPath = Path.Combine(
                resultsPath,
                "training_epochs.csv"
            );

            string checkpointPath = Path.Combine(
                resultsPath,
                "checkpoints"
            );

            var trainer = new ResNetTrainer(
                model,
                batchLoader,
                csvPath,
                checkpointPath,
                config
            );

            trainer.Train(
                trainingSamples,
                validationSamples,
                config.Epochs,
                config.ExperimentName
            );
        }

        public void RunAll(
            List<ExperimentConfig> experiments)
        {
            foreach (var experiment in experiments)
            {
                Run(experiment);
            }
        }
    }
}
