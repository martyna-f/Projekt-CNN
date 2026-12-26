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

        public string DataVersion { get; set; } = "v1";

        public int BatchSize { get; set; } = 4;

        public int ImageSize { get; set; } = 96;

        public int Epochs { get; set; } = 4;

        public double LearningRate { get; set; } = 0.001;

        public string Optimizer { get; set; } = "Adam";

        public double Momentum { get; set; } = 0.9;

        public double WeightDecay { get; set; } = 0.0001;

        public bool Normalize { get; set; } = false;

        public bool Augmentation { get; set; } = false;

        public double Dropout { get; set; } = 0.0;

        public bool TransferLearning { get; set; } = false;

        public bool ValidateEveryEpoch { get; set; } = true;

        public int Seed { get; set; } = 42;

        public void Validate()
        {
            if (string.IsNullOrWhiteSpace(ExperimentName))
                throw new ArgumentException("Brak nazwy eksperymentu.");

            if (ExperimentName.IndexOfAny(
                Path.GetInvalidFileNameChars()) >= 0)
                throw new ArgumentException("Nieprawidłowa nazwa eksperymentu.");

            if (string.IsNullOrWhiteSpace(Architecture))
                throw new ArgumentException("Brak nazwy architektury.");

            if (string.IsNullOrWhiteSpace(DataVersion))
                throw new ArgumentException("Brak wersji zbioru danych.");

            if (BatchSize <= 0)
                throw new ArgumentException("BatchSize musi być większy od 0.");

            if (ImageSize <= 0)
                throw new ArgumentException("ImageSize musi być większy od 0.");

            if (Epochs <= 0)
                throw new ArgumentException("Epochs musi być większe od 0.");

            if (LearningRate <= 0 ||
                double.IsNaN(LearningRate) ||
                double.IsInfinity(LearningRate))
                throw new ArgumentException("Nieprawidłowy LearningRate.");

            if (Dropout < 0 || Dropout >= 1 ||
                double.IsNaN(Dropout) ||
                double.IsInfinity(Dropout))
                throw new ArgumentException("Dropout musi należeć do [0, 1).");

            if (Momentum < 0 || Momentum >= 1 ||
                double.IsNaN(Momentum) ||
                double.IsInfinity(Momentum))
                throw new ArgumentException("Momentum musi należeć do [0, 1).");

            if (WeightDecay < 0 ||
                double.IsNaN(WeightDecay) ||
                double.IsInfinity(WeightDecay))
                throw new ArgumentException("Nieprawidłowy WeightDecay.");

            if (Seed < 0)
                throw new ArgumentException("Seed nie może być ujemny.");

            if (!Device.Equals("CPU", StringComparison.OrdinalIgnoreCase) &&
                !Device.Equals("GPU", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("Wybierz CPU lub GPU.");

            if (string.IsNullOrWhiteSpace(Optimizer))
                throw new ArgumentException("Nie podano optymalizatora.");

            if (!Optimizer.Equals("Adam", StringComparison.OrdinalIgnoreCase) &&
                !Optimizer.Equals("SGD", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("Wybierz Adam lub SGD.");
        }
    }
}


