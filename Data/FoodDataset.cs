using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.IO;

namespace Projekt___testowanie_i_optymalizacja.Data
{
    public class FoodSample
    {
        public string ImagePath { get; set; }
        public int Label { get; set; }

        public FoodSample(string imagePath, int label)
        {
            ImagePath = imagePath;
            Label = label;
        }
    }
    public class FoodDataset
    {
        private readonly string rootPath;
        private readonly string[] classNames;

        private readonly string[] supportedExtensions =
        {
            ".jpg", ".jpeg", ".png"
        };

        public FoodDataset(string rootPath)
        {
            this.rootPath = rootPath;

            string trainingPath = Path.Combine(rootPath, "training");

            if (!Directory.Exists(trainingPath))
                throw new DirectoryNotFoundException(
                    $"Nie znaleziono folderu: {trainingPath}");

            classNames = Directory.GetDirectories(trainingPath)
                .Select(path => Path.GetFileName(path)!)
                .OrderBy(name => name, StringComparer.OrdinalIgnoreCase)
                .ToArray();

            if (classNames.Length == 0)
                throw new Exception("Nie znaleziono kategorii jedzenia!");

            ValidateSplit("validation");
            ValidateSplit("evaluation");
        }

        private void ValidateSplit(string split)
        {
            string splitPath = Path.Combine(rootPath, split);

            if (!Directory.Exists(splitPath))
                throw new DirectoryNotFoundException(
                    $"Brak folderu: {splitPath}");

            var folders = Directory.GetDirectories(splitPath)
                .Select(Path.GetFileName)
                .ToHashSet(StringComparer.OrdinalIgnoreCase);

            foreach (string className in classNames)
            {
                if (!folders.Contains(className))
                {
                    throw new Exception(
                        $"Brak kategorii {className} w folderze {split}!");
                }
            }
        }

        public List<FoodSample> LoadSamples(string split)
        {
            string splitPath = Path.Combine(rootPath, split);

            if (!Directory.Exists(splitPath))
                throw new DirectoryNotFoundException(splitPath);

            List<FoodSample> samples = new List<FoodSample>();

            for (int label = 0; label < classNames.Length; label++)
            {
                string categoryPath = Path.Combine(
                    splitPath, classNames[label]);

                if (!Directory.Exists(categoryPath))
                    continue;

                var files = Directory.GetFiles(categoryPath)
                    .Where(file => supportedExtensions.Contains(
                        Path.GetExtension(file),
                        StringComparer.OrdinalIgnoreCase));

                foreach (string file in files)
                {
                    samples.Add(new FoodSample(file, label));
                }
            }

            return samples;
        }

        public string[] GetClassNames()
        {
            return classNames;
        }

        public int GetClassCount()
        {
            return classNames.Length;
        }

        public void PrintStatistics()
        {
            Console.WriteLine("\n---------- FOOD-11 ----------");

            Console.WriteLine($"Liczba klas: {GetClassCount()}");

            for (int i = 0; i < classNames.Length; i++)
            {
                Console.WriteLine($"{i}: {classNames[i]}");
            }

            Console.WriteLine("\nLiczba zdjęć:");

            foreach (string split in new[]
            {
                "training", "validation", "evaluation"
            })
            {
                var samples = LoadSamples(split);

                Console.WriteLine(
                    $"{split}: {samples.Count} zdjęć");
            }

            Console.WriteLine("----------------------------");
        }
    }
}
