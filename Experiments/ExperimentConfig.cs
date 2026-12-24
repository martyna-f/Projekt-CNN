using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.IO;

namespace Projekt___testowanie_i_optymalizacja.Experiments
{
    public class ExperimentConfig
    {
        public string ExperimentName { get; set; } = "experiment";

        public string Architecture { get; set; } = "ResNet50";

        public string Device { get; set; } = "CPU";

        public int BatchSize { get; set; } = 4;

        public int ImageSize { get; set; } = 96;

        public int Epochs { get; set; } = 4;

        public double LearningRate { get; set; } = 0.001;

        public bool Normalize { get; set; } = false;

        public bool Augmentation { get; set; } = false;

        public double Dropout { get; set; } = 0.0;

        public bool TransferLearning { get; set; } = false;

        public bool ValidateEveryEpoch { get; set; } = true;

        public int Seed { get; set; } = 42;

        public void Validate()
        {
            if (string.IsNullOrWhiteSpace(ExperimentName))
                throw new ArgumentException(
                    "Brak nazwy eksperymentu.");

            if (string.IsNullOrWhiteSpace(Architecture))
                throw new ArgumentException(
                    "Brak nazwy architektury.");

            if (BatchSize <= 0)
                throw new ArgumentException(
                    "BatchSize musi być większy od 0.");

            if (ImageSize <= 0)
                throw new ArgumentException(
                    "ImageSize musi być większy od 0.");

            if (Epochs <= 0)
                throw new ArgumentException(
                    "Epochs musi być większe od 0.");

            if (LearningRate <= 0 ||
                double.IsNaN(LearningRate) ||
                double.IsInfinity(LearningRate))
            {
                throw new ArgumentException(
                    "LearningRate musi być poprawną liczbą większą od 0.");
            }

            if (Dropout < 0 || Dropout >= 1 ||
                double.IsNaN(Dropout))
            {
                throw new ArgumentException(
                    "Dropout musi być z zakresu [0, 1).");
            }

            if (Seed < 0)
                throw new ArgumentException(
                    "Seed nie może być ujemny.");

            if (!Device.Equals(
                "CPU",
                StringComparison.OrdinalIgnoreCase) &&
                !Device.Equals(
                "GPU",
                StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException(
                    "Nieobsługiwane urządzenie. Wybierz CPU lub GPU.");
            }

            if (ExperimentName.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            {
                throw new ArgumentException(
                    "Nieprawidłowa nazwa eksperymentu.");
            }
        }
    }
}